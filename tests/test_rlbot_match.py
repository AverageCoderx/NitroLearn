"""Play a match (nitro.rlbot_match): the match asked of RLBot, each step on the way, and why it did not start.
RLBot's server is played by a stand-in here; crates/nitro_core/examples/pretend_rlbot_server.rs plays whole
ones."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from nitro import export, loadout, rlbot_match
from nitro.rlbot_match import ITSELF, YOU, Made, Match, MatchError, Plan

PROGRAM = "nitro_bot.exe" if sys.platform == "win32" else "nitro_bot"


def bot_folder(folder: Path, steps: int = 1000, name: str = "Mawk", agent: str = "nitrolearn/mawk") -> Path:
    folder.mkdir(parents=True)
    text = export._bot_toml(name, agent, f"Trained with NitroLearn: run x, {steps:,} agent steps", 1)
    export._write_text(folder / "bot.toml", text)
    (folder / "loadout.toml").write_text(loadout.to_toml(loadout.DEFAULT), encoding="utf-8")
    (folder / "policy.nwt").write_bytes(b"policy")
    (folder / PROGRAM).write_bytes(b"program")
    return folder


class Clock:
    def __init__(self) -> None:
        self.at = 100.0

    def __call__(self) -> float:
        return self.at

    def sleep(self, seconds: float) -> None:
        self.at += seconds


class Server:
    """What RLBot's server would send, one answer a call; `log` lines appear before the answer they are
    with."""

    def __init__(self, clock: Clock, log: Path, says: list[Any]) -> None:
        self.clock, self.log, self.says = clock, log, says
        self.wanted: dict[str, Any] = {}
        self.stopped: list[bool] = []

    def start(self, wanted: str) -> None:
        self.wanted = json.loads(wanted)

    def follow(self, seconds: float) -> str | None:
        self.clock.at += seconds
        said = self.says.pop(0) if self.says else None
        if isinstance(said, tuple):
            with self.log.open("a", encoding="utf-8") as file:
                file.write(said[0] + "\n")
            said = said[1]
        return json.dumps(said) if isinstance(said, dict) else said

    def stop(self, server: bool) -> None:
        self.stopped.append(server)


def seen(
    phase: str = "Active", score: tuple[int, int] = (0, 0), frame: int = 1, acting: bool = True
) -> dict[str, Any]:
    cars = [
        {"name": "Player", "team": 0, "is_bot": False, "acting": True, "goals": 0},
        {"name": "Mawk", "team": 1, "is_bot": True, "acting": acting, "goals": 0},
    ]
    return {
        "phase": phase, "frame": frame, "time_remaining": 61.4, "overtime": False, "unlimited": False,
        "score": list(score), "cars": cars,
    }  # fmt: skip


Playing = Callable[..., tuple[int, dict[str, Any], Server]]


@pytest.fixture
def playing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Playing:
    monkeypatch.setattr(rlbot_match, "game_without_rlbot", lambda: False)
    monkeypatch.setattr(rlbot_match, "game_runs", lambda: True)

    def play(says: list[Any], plan: Plan | None = None, **options: Any) -> tuple[int, dict[str, Any], Server]:
        run = tmp_path / "runs" / "mawk"
        run.mkdir(parents=True, exist_ok=True)
        if not (tmp_path / "bots" / "mawk").exists():
            bot_folder(tmp_path / "bots" / "mawk")
        clock = Clock()
        server = Server(clock, run / rlbot_match.SERVER_LOG, says)
        match = Match(
            plan or Plan("mawk", launcher="Epic"), run, tmp_path / "bots" / "mawk", None,
            connect=lambda port, patience: server, now=clock, sleep=clock.sleep, **options,
        )  # fmt: skip
        code = match.play()
        status = rlbot_match.read_status(run)
        assert status is not None
        return code, status, server

    return play


def test_a_match_against_you_from_the_press_to_the_result(playing: Playing, tmp_path: Path) -> None:
    code, status, server = playing([
        ("INFO RLBotServer LaunchManager: Launching Rocket League via Epic: ...", None),
        ("INFO RLBotServer BridgeHandler: Connected to Rocket League", None),
        ("INFO RLBotServer LaunchManager: Launched bot: Mawk", None),
        ("INFO RLBotServer MatchStarter: Agents ready: 1 / 1", None),
        seen("Countdown"),
        seen(frame=2),
        seen("Ended", (3, 1), frame=3),
    ])  # fmt: skip
    assert code == 0 and status["phase"] == "ended" and status["score"] == [3, 1]
    assert [s["state"] for s in status["steps"]] == ["done"] * 5
    human, mine = server.wanted["cars"]
    assert human == {"kind": "human", "team": 0}
    assert (mine["team"], mine["name"], mine["agent_id"]) == (1, "Mawk", "nitrolearn/mawk")
    assert mine["root_dir"] == str((tmp_path / "bots" / "mawk").resolve())
    assert "policy.nwt" in mine["run_command"] and mine["loadout"]["car_id"] == 23
    assert server.wanted["launcher"] == "Epic" and server.wanted["length"] == "FiveMinutes"
    assert server.stopped == []  # RLBot's own window started that server: it stays
    (played,) = rlbot_match.results(tmp_path / "runs" / "mawk")
    assert played["score"] == [1, 3] and played["you"] and played["steps"] == 1000


def test_the_newest_save_is_put_in_first_and_a_damaged_folder_made_again(
    playing: Playing, tmp_path: Path
) -> None:
    bot, made = tmp_path / "bots" / "mawk", []
    bot_folder(bot)

    def make() -> None:
        made.append(rlbot_match.kept_name(bot))
        export._write_text(bot / "bot.toml", export._bot_toml("Mawk", "a/b", "2,000 agent steps", 1))

    ends = [seen(), seen("Ended")]
    playing(list(ends), made=[Made("mawk", bot, 1000, make)])
    assert made == []
    playing(list(ends), made=[Made("mawk", bot, 2000, make)])
    assert len(made) == 1
    whole = (bot / "bot.toml").read_bytes()
    (bot / "bot.toml").write_bytes(whole.replace(b"\n", b"\r\r\n"))
    assert "damaged" in str(rlbot_match.folder_problem(bot))
    code, _, _ = playing(list(ends), made=[Made("mawk", bot, 2000, make)])
    assert code == 0 and len(made) == 2 and made[1] == "Mawk"
    (bot / "policy.nwt").unlink()  # one without a policy file is never made over
    playing(list(ends), made=[Made("mawk", bot, 3000, make)])
    assert len(made) == 2


def test_a_bot_whose_program_ends_says_so_and_the_next_try_makes_it_anew(
    playing: Playing, tmp_path: Path
) -> None:
    gone = [
        ("INFO RLBotServer LaunchManager: Launched bot: Mawk", None),
        ("'nitro_bot.exe' is not recognized as an internal or external command,", None),
        ("ERROR RLBotServer LaunchManager: Bot Mawk exited with error code 1. See previous logs.", None),
    ]
    code, status, _ = playing(gone)
    assert code == 1 and status["phase"] == "failed"
    assert "missing or could not be started" in status["why"] and "not recognized" in status["details"]
    assert [a["do"] for a in status["actions"]] == ["play_again"]
    made: list[int] = []
    bot = Made("mawk", tmp_path / "bots" / "mawk", 1000, lambda: made.append(1))
    playing([seen(), seen("Ended")], made=[bot])
    playing([seen(), seen("Ended")], made=[bot])
    assert made == [1]


@pytest.mark.parametrize(
    ("says", "words", "at"),
    [
        ([], "Rocket League is open, but RLBot got no answer", "game"),
        ([("LaunchManager: Launched bot: Mawk", None)], "never joined the match", "game"),
        ([("BridgeHandler: Connected to Rocket League", None), ("Agents ready: 1 / 1", None)],
        "did not begin", "play"), ([seen()], "stopped answering", "play"),
        ([seen(), "closed"], "RLBot closed", "play"),
        ([("LaunchManager: Unable to find Rocket League installation", None)],
        "could not open Rocket League", "game"), ],
)  # fmt: skip
def test_what_hangs_says_what_it_waits_for(playing: Playing, says: list[Any], words: str, at: str) -> None:
    code, status, _ = playing(says)
    assert code == 1 and words in status["why"]
    assert [s["name"] for s in status["steps"] if s["state"] == "failed"] == [at]
    assert status["actions"]


def test_closing_rocket_league_ends_the_match_early_without_a_fault(
    playing: Playing, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RLBot's server goes first, and the game a moment after it."""
    runs = [True, True, False]
    monkeypatch.setattr(rlbot_match, "game_runs", lambda: runs.pop(0))
    code, status, _ = playing([seen(), "closed"])
    assert code == 0 and status["phase"] == "stopped" and not status["why"] and runs == []
    assert "failed" not in [s["state"] for s in status["steps"]]


@pytest.mark.parametrize("colour", ["", "\x1b[38;20m", "\x1b[1;31m"])
def test_the_servers_words_are_read_and_shown_without_their_colours(tmp_path: Path, colour: str) -> None:
    off = "\x1b[0m" if colour else ""
    said = [
        f"{colour}INFO{off} RLBotServer {colour}MatchStarter{off}: Agents ready: {colour}1 / 1{off}",
        f"{colour}ERROR RLBotServer LaunchManager: Bot Mawk{off} exited with error code {colour}1{off}.",
    ]
    (tmp_path / "log").write_text("\n".join(said) + "\n", encoding="utf-8")
    log = rlbot_match.ServerLog(tmp_path / "log")
    ready, gone = log.news()
    assert rlbot_match._AGENTS.search(ready) and rlbot_match._EXITED.search(gone)
    assert gone == "ERROR RLBotServer LaunchManager: Bot Mawk exited with error code 1."
    assert log.tail() == f"{ready}\n{gone}" and "\x1b" not in log.tail()


def test_a_bot_that_stands_still_is_named_with_its_own_words(playing: Playing, tmp_path: Path) -> None:
    bot = bot_folder(tmp_path / "bots" / "mawk")
    text = "7 nitro_bot: the match has 2 players, but the policy was trained for 1v1; coasting."
    (bot / rlbot_match.BOT_LOG).write_text(text, encoding="utf-8")
    still = [seen(frame=i, acting=False) for i in range(40)]
    _, status, _ = playing([*still, "closed"])
    assert "mawk is not moving" in status["warning"] and "trained for 1v1" in status["warning"]


def test_ending_the_match_closes_what_was_opened(playing: Playing, tmp_path: Path, monkeypatch: Any) -> None:
    follow = Server.follow

    def stop_soon(self: Server, seconds: float) -> str | None:
        (tmp_path / "runs" / "mawk" / rlbot_match.STOP).touch()
        return follow(self, seconds)

    monkeypatch.setattr(Server, "follow", stop_soon)
    code, status, server = playing([seen()])
    assert code == 0 and status["phase"] == "stopped" and server.stopped == [False]
    assert not (tmp_path / "runs" / "mawk" / rlbot_match.STOP).exists()
    assert rlbot_match.results(tmp_path / "runs" / "mawk") == []


def test_everybody_gets_a_car(tmp_path: Path) -> None:
    mine, other = bot_folder(tmp_path / "a"), bot_folder(tmp_path / "b", name="Other")

    def teams(plan: Plan) -> list[tuple[str, int]]:
        return [(c["kind"], c["team"]) for c in rlbot_match.cars(plan, mine)]

    assert teams(Plan("a", YOU, size=2, team=1)) == [("human", 1), ("bot", 1), ("bot", 0), ("bot", 0)]
    assert teams(Plan("a", ITSELF)) == [("bot", 0), ("bot", 1)]
    assert teams(Plan("a", "psyonix:Pro", team=1)) == [("bot", 1), ("psyonix", 0)]
    ids = [c["agent_id"] for c in rlbot_match.cars(Plan("a", str(other / "bot.toml")), mine)]
    assert ids == ["nitrolearn/mawk", "nitrolearn/mawk-2"]  # the same id would swap their cars
    with pytest.raises(MatchError, match="b cannot play"):
        (other / PROGRAM).unlink()
        rlbot_match.cars(Plan("a", str(other)), mine)


def test_where_rocket_league_is_from(tmp_path: Path) -> None:
    library = tmp_path / "games"
    (tmp_path / "steam/steamapps").mkdir(parents=True)
    (library / "steamapps").mkdir(parents=True)
    path = str(library).replace("\\", "\\\\")
    (tmp_path / "steam/steamapps/libraryfolders.vdf").write_text(
        f'"1" {{ "path"  "{path}" }}', encoding="utf-8"
    )
    assert not rlbot_match.on_steam(str(tmp_path / "steam")) and not rlbot_match.on_steam("")
    (library / "steamapps/appmanifest_252950.acf").touch()
    assert rlbot_match.on_steam(str(tmp_path / "steam"))
    manifests = tmp_path / "Epic/EpicGamesLauncher/Data/Manifests"
    manifests.mkdir(parents=True)
    (manifests / "a.item").write_text("damaged", encoding="utf-8")
    assert not rlbot_match.on_epic(str(tmp_path))
    (manifests / "b.item").write_text('{"AppName": "Sugar"}', encoding="utf-8")
    assert rlbot_match.on_epic(str(tmp_path))


def test_the_bot_program_in_use_is_left_alone_when_it_is_the_same(tmp_path: Path, monkeypatch: Any) -> None:
    built, place = tmp_path / "built", tmp_path / "there"
    built.write_bytes(b"program")
    export._put_program(built, place)

    def refused(*_: Any) -> None:
        raise PermissionError("in use")

    monkeypatch.setattr(export.shutil, "copy2", refused)
    export._put_program(built, place)
    built.write_bytes(b"newer program")
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(export.ExportError, match="End that match"):
        export._put_program(built, place)


def test_bots_with_alike_names_have_ids_of_their_own() -> None:
    ids = [export.agent_id_of(name) for name in ("bot-1", "bot.1", "Bot_1")]
    assert ids[0] == "nitrolearn/bot-1" and ids[2] == "nitrolearn/bot_1" and len(set(ids)) == 3


def test_what_only_you_can_mend_is_said_before_anything_is_made(
    playing: Playing, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[int] = []
    old = Made("mawk", tmp_path / "bots" / "mawk", 9999, lambda: made.append(1))
    monkeypatch.setattr(rlbot_match, "game_without_rlbot", lambda: True)
    _, status, server = playing([], made=[old])
    assert "not through RLBot" in status["why"] and made == [] and server.wanted == {}
    assert [s["name"] for s in status["steps"] if s["state"] == "failed"] == ["game"]

    def nobody(port: int, patience: float) -> None:
        raise ConnectionRefusedError

    for program, words, does in (
        (None, "not on this PC yet", "set_up_rlbot"),
        (tmp_path / "RLBotServer", "open it once", "open_rlbot"),
    ):
        run, bot = tmp_path / "runs" / "mawk", tmp_path / "bots" / "mawk"
        assert Match(Plan("mawk"), run, bot, program, connect=nobody, made=[old]).play() == 1
        status = rlbot_match.read_status(run) or {}
        assert words in status["why"] and status["actions"][0]["do"] == does and made == []
