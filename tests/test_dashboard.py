"""The dashboard: every setting described from its own definition, changes held until
Apply and written with the file's comments kept, bots started, stopped and restarted by Apply, and the page
itself."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from browser import open_bot, open_chromium, playwright_or_skip
from nitro.config.loader import parse_toml
from nitro.config.schema import NitroConfig
from nitro.dashboard import api as dashboard_api
from nitro.dashboard import bots, charts, describe, edits, layout
from nitro.dashboard import rewards as dashboard_rewards
from nitro.dashboard.api import Api
from nitro.dashboard.app import page_source
from nitro.dashboard.jobs import CONSOLE, read_console
from nitro.runs import FIXED_SETTINGS, RunFolder, fixed_settings

ROOT = Path(__file__).parents[1]
MESHES = Path(os.environ.get("NITRO_TEST_MESHES", ROOT / "collision_meshes"))
NEEDS_MESHES = pytest.mark.skipif(not (MESHES / "soccar").is_dir(), reason=f"no collision meshes in {MESHES}")

TINY = f"""# a tiny bot for the dashboard's tests
[paths]
collision_meshes = "{MESHES.as_posix()}"

[run]
device = "cpu"
seed = 3
checkpoint_minutes = 60   # saves come from Stop, not the clock

[env]
num_arenas = 2
threads = 2

[terminals]
no_touch_seconds = 2

[model]
policy = [16]
value = [16]

[ppo]
steps_per_iteration = 160
minibatches = 1
policy_lr = 3e-4  # the learning rate

[[state_setters]]
name = "kickoff"
"""


def make_bot(runs: Path, name: str, text: str = TINY, saves: int = 0) -> RunFolder:
    settings = runs.parent / f"{name}.toml"
    settings.write_text(text, encoding="utf-8")
    folder = RunFolder.create(runs, name, settings)
    for k in range(saves):
        save = folder.checkpoints / f"{(k + 1) * 1000:012d}"
        save.mkdir()
        (save / "state.pt").write_bytes(b"")
    return folder


def items(sections: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for section in sections:
        out.update({item["path"]: item for item in section["items"]})
        out.update(items(section["sections"]))
    return out


def test_every_setting_is_described_with_its_help_and_the_networks_settings_lock_once_saved() -> None:
    config = parse_toml(TINY, NitroConfig, file=Path("tiny.toml"), base_dir=ROOT)
    found = items(describe.describe(config, TINY, locked=False))
    expected = set()
    for section in dataclasses.fields(NitroConfig):
        value = getattr(config, section.name)
        if dataclasses.is_dataclass(value):
            for f in dataclasses.fields(value):
                child = getattr(value, f.name)
                if not dataclasses.is_dataclass(child):
                    expected.add(f"{section.name}.{f.name}")
    expected -= set(layout.NOT_SHOWN)
    assert expected <= set(found), sorted(expected - set(found))
    assert not set(layout.NOT_SHOWN) & set(found), "a setting left out of the editor is not described"
    lr = found["ppo.policy_lr"]
    assert lr["label"] == "Policy learning rate" and lr["kind"] == "float" and lr["value"] == 3e-4
    assert lr["help"] and lr["written"] and not lr["fixed"]
    assert found["model.encoder"]["kind"] == "choice" and "attention" in found["model.encoder"]["options"]
    assert found["model.policy"]["kind"] == "numbers" and found["model.policy"]["value"] == [16]
    assert found["run.deterministic"]["kind"] == "bool" and not found["run.deterministic"]["written"]
    assert not any(item["fixed"] for item in found.values()), "a bot without saves can still change anything"
    locked = items(describe.describe(config, TINY, locked=True))
    assert {p for p, item in locked.items() if item["fixed"]} == set(FIXED_SETTINGS) & set(locked)
    json.dumps(describe.describe(config, TINY, locked=True), allow_nan=False)  # the window can carry it


def test_the_default_shown_is_the_settings_own_but_the_layer_sizes_show_the_starters() -> None:
    """On a new bot's Settings tab, "Back to default" must not shrink its networks to the built-in size
    that only old settings files and the practice tasks use."""
    found = items(describe.describe(NitroConfig(), "", locked=False))
    for path in ("model.policy", "model.value"):
        assert found[path].pop("default") == [512, 512, 512], path
        assert found[path].pop("value") == [256, 256, 256], "what a file that leaves it out gets"
    wrong = [
        path
        for path, item in found.items()
        if item.get("default") is not None
        and "value" in item
        and item["kind"] != "other"
        and item["default"] != item["value"]
    ]
    assert wrong == [], "of the built-in settings every other default is their value"


def test_values_from_the_window_are_checked_and_written_with_the_files_comments_kept(tmp_path: Path) -> None:
    config = parse_toml(TINY, NitroConfig, file=tmp_path / "t.toml", base_dir=ROOT)
    found = items(describe.describe(config, TINY, locked=False))
    assert edits.convert(found["ppo.policy_lr"], "2e-4") == 2e-4
    assert edits.convert(found["env.tick_skip"], "4") == 4
    assert edits.convert(found["model.policy"], "512, 512") == [512, 512]
    assert edits.convert(found["model.encoder"], "attention") == "attention"
    assert edits.convert(found["run.deterministic"], True) is True
    for item, bad in (("env.tick_skip", "abc"), ("env.tick_skip", "4.5"), ("model.encoder", "big")):
        with pytest.raises(edits.EditError):
            edits.convert(found[item], bad)
    with pytest.raises(edits.EditError, match="smallest"):
        edits.convert(found["env.num_arenas"], "0")
    text = edits.written(TINY, {"ppo.policy_lr": 2e-4, "run.deterministic": True, "env.threads": None})
    assert "# a tiny bot for the dashboard's tests" in text and "# saves come from Stop" in text
    assert "policy_lr = 0.0002" in text and "threads" not in text
    written = parse_toml(text, NitroConfig, file=tmp_path / "t.toml", base_dir=ROOT)
    assert written.ppo.policy_lr == 2e-4 and written.run.deterministic is True
    assert written.env.threads == NitroConfig().env.threads, "a removed line goes back to the default"
    assert edits.written(TINY, {"selfplay.enabled": True}).rstrip().endswith("[selfplay]\nenabled = true")
    assert edits.problems(
        edits.written(TINY, {"env.tick_skip": 1}), tmp_path / "t.toml", ROOT
    )  # delay 1 >= 1


def test_changes_wait_for_apply_and_refuse_what_the_bot_cannot_take(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    folder = make_bot(runs, "saved", saves=2)
    api = Api(ROOT, runs)
    before = folder.settings.read_text(encoding="utf-8")
    assert api.stage("saved", "ppo.policy_lr", "0.0002") == {"pending": {"ppo.policy_lr": 0.0002}}
    refused = api.stage("saved", "model.policy", "64, 64")
    assert "networks were made with this" in refused["error"], "fixed once the bot has saves"
    assert "whole number" in api.stage("saved", "env.tick_skip", "abc")["error"]
    assert 'smaller than "Physics ticks per decision"' in api.stage("saved", "env.tick_skip", "1")["error"], (
        "the whole file is checked (the delay of 1 must be below the tick skip)"
    )
    assert api.stage("saved", "no.such", 1)["error"]
    assert folder.settings.read_text(encoding="utf-8") == before, "nothing written before Apply"
    assert api.home()["bots"][0]["pending_count"] == 1
    assert api.unstage("saved", "ppo.policy_lr") == {"pending": {}}
    api.stage("saved", "ppo.policy_lr", "0.0002")
    api.stage("saved", "run.deterministic", True)
    assert api.apply("saved") == {"applied": 2, "restarting": False, "undo": True}
    after = folder.settings.read_text(encoding="utf-8")
    assert "policy_lr = 0.0002  # the learning rate" in after, "the line's own comment stays"
    assert "# saves come from Stop, not the clock" in after
    assert folder.load_settings().run.deterministic is True and api.bot("saved")["pending"] == {}
    api.stage("saved", "ppo.policy_lr", "0.0005")
    assert api.discard("saved") == {"pending": {}} and api.apply("saved") == {"applied": 0}


def test_notes_preferences_new_bots_and_copies(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    make_bot(runs, "first", saves=1)
    api = Api(ROOT, runs)
    assert api.set_note("first", "setting:ppo.policy_lr", "lowered at 600M")["notes"] == {
        "setting:ppo.policy_lr": "lowered at 600M"
    }
    assert api.bot("first")["notes"]["setting:ppo.policy_lr"] == "lowered at 600M"
    assert api.set_note("first", "setting:ppo.policy_lr", "  ")["notes"] == {}, "an empty note is removed"
    assert api.home()["prefs"] == {"theme": "dark"}, "dark by default"
    api.set_pref("theme", "light")
    assert Api(ROOT, runs).home()["prefs"]["theme"] == "light"
    assert [b["name"] for b in api.home()["bots"]] == ["first"], "the preferences folder is not a bot"
    assert api.home()["rlbot_ready"] is False, "no RLBot chosen yet, none installed"
    older = tmp_path / "RLBotGUIX" / "RLBot.exe"
    v5 = tmp_path / "RLBot5" / "bin" / "launcher.exe"
    for program in (older, v5):
        program.parent.mkdir(parents=True)
        program.touch()
    api.set_pref("rlbot_program", str(older))
    assert api.home()["rlbot_ready"] is False, "an older RLBot does not count as chosen"
    api.set_pref("rlbot_program", str(v5))
    assert api.home()["rlbot_ready"] is True
    v5.unlink()
    assert api.home()["rlbot_ready"] is False, "a program that is gone is asked for again"
    api.set_pref("rlbot_program", "")
    assert api.copy_bot("first", "second", True) == {"made": "second", "notes": []}
    second = RunFolder(runs / "second")
    info = json.loads(second.info.read_text(encoding="utf-8"))
    assert "start_from" not in info, "the transfer is in its settings file, not hidden in run.json"
    assert info["settings_dir"] == json.loads((runs / "first" / "run.json").read_text())["settings_dir"]
    assert second.load_settings().start_from.source == "first" and not second.complete_checkpoints()
    assert api.copy_bot("first", "plain", False) == {"made": "plain", "notes": []}
    assert "start_from" not in json.loads((runs / "plain" / "run.json").read_text())
    assert RunFolder(runs / "plain").load_settings().start_from.source == "", "from scratch"
    for bad in ("second", "../escape", "", "has space"):
        assert api.copy_bot("first", bad, True)["error"]
    assert api.bot("../first")["error"] and api.bot("nobody")["error"]
    assert api.new_bot("third", "no_such_preset")["error"]


def test_a_bot_made_with_an_odd_name_opens_and_no_new_one_is_made(tmp_path: Path) -> None:
    """`nitro train --name "my bot"` was once accepted: that bot opens; only folders in runs are bots."""
    runs = tmp_path / "runs"
    make_bot(runs, "my bot")
    make_bot(runs, ".hidden")
    make_bot(runs / "a", "b")
    api = Api(ROOT, runs)
    assert api.bot("my bot")["name"] == "my bot"
    for name in ("a/b", ".hidden", "..", "", "no such", str(runs / "my bot")):
        assert "is not a bot name" in api.bot(name)["error"], name
    assert "letters, digits" in api.copy_bot("my bot", "my bot 2", False)["error"]


def test_a_bot_with_broken_settings_is_listed_with_its_problem_not_a_crash(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    folder = make_bot(runs, "broken")
    folder.settings.write_text(TINY.replace("threads = 2", "threads = -5"), encoding="utf-8")
    api = Api(ROOT, runs)
    listed = api.home()["bots"][0]
    assert listed["status"] == "problem" and "threads" in listed["problem_details"]
    assert "must be at least" in listed["problem"] and "env.threads" not in listed["problem"]
    shown = api.bot("broken")
    assert shown["settings"] == [] and "threads" in shown["problem_details"]


def test_one_bot_with_damaged_files_never_hides_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    for name in ("cut", "gone", "list", "marker", "odd", "waiting", "well"):
        make_bot(runs, name, saves=1)
    api = Api(ROOT, runs)
    api._reward_pending["waiting"] = []  # changes wait, and the file they are compared with is gone
    (runs / "waiting" / "settings.toml").unlink()
    (runs / "cut" / "run.json").write_text('{"settings_dir": "/ho', encoding="utf-8")
    (runs / "gone" / "settings.toml").unlink()
    (runs / "list" / "run.json").write_text("[]", encoding="utf-8")
    summary = bots.summary

    def fails_for_odd(folder: RunFolder, changed: float | None = None) -> dict[str, Any]:
        if folder.root.name == "odd":
            raise TypeError("odd")
        return summary(folder, changed)

    monkeypatch.setattr(bots, "summary", fails_for_odd)
    for marker in ("[]", '{"pid": null}', '{"pid": "x"}', "7"):
        (runs / "marker" / bots.RUNNING).write_text(marker, encoding="utf-8")
        listed = {b["name"]: b for b in api.home()["bots"]}
        assert {n: b["status"] for n, b in listed.items()} == {
            **dict.fromkeys(("cut", "gone", "list", "odd", "waiting"), "problem"),
            **dict.fromkeys(("marker", "well"), "stopped"),
        }
    for name, file in (("cut", "run.json"), ("list", "run.json"), ("gone", "settings.toml"), ("waiting", "")):
        shown = api.bot(name)
        assert shown["settings"] == [] and shown["damaged"] and "error" not in shown
        assert file in shown["problem"] and "still" in shown["problem"]


def test_a_bot_with_an_odd_file_opens_and_one_locked_for_a_moment_comes_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    folder = make_bot(runs, "one", saves=2)
    api = Api(ROOT, runs)
    (folder.root / "pretrained").mkdir()
    for file in ("wandb_run.json", "pretrained/pretrain.json"):
        for text in ("[]", "null"):
            (folder.root / file).write_text(text, encoding="utf-8")
            assert api.home()["bots"][0]["status"] == "stopped" and api.bot("one")["settings"], file
    # A file nothing guards: the page still opens, and says so without Python's words.
    with monkeypatch.context() as patch:
        patch.setattr(bots, "newest", lambda _: [].get)  # type: ignore[attr-defined]
        for shown in (api.home()["bots"][0], api.bot("one")):
            assert shown["damaged"] and (shown["saves"], shown["agent_steps"]) == (2, 2000)
            assert shown["problem"].endswith("cannot show it. Its saves are still in its folder.")
        assert "damaged" in api.bot("one", {"settings": "x"})["error"], "an open page keeps its numbers"
    read = Path.read_text
    os.utime(folder.settings, (1, 1))  # changed: read again

    def held(file: Path, *args: Any, **kwargs: Any) -> str:
        if file == folder.settings:
            raise PermissionError(13, "Permission denied", str(file))
        return read(file, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", held)
        shown = api.bot("one")
        assert shown["damaged"] and "settings.toml right now; another program" in shown["problem"]
        assert str(tmp_path) not in shown["problem"]
    shown = api.bot("one")
    assert shown["status"] == "stopped" and shown["settings"], "read again once the file is free"


def test_a_line_of_the_settings_file_that_cannot_be_read_is_shown(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "typo", TINY.replace("threads = 2", "threads = two  # of them"))
    said = bots.listed_settings(folder)[1]
    line = TINY.splitlines().index("threads = 2") + 1
    assert said.startswith(f"Line {line} is not written the way") and "Nothing is lost" in said, said
    details = bots.summary(folder)["problem_details"]
    assert details.startswith(f"Line {line}:  threads = two\n    this line cannot be read"), details
    folder.settings.write_bytes(TINY.encode() + b"# caf\xe9\n")  # saved as ANSI
    assert "cannot read" in bots.listed_settings(folder)[1] and not bots.damaged(folder)
    assert bots.summary(folder)["problem_actions"][0]["do"] == "repair_settings"


def test_running_bots_are_found_by_their_marker_and_a_live_process(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "a")
    assert bots.running(folder) is None
    (folder.root / bots.RUNNING).write_text(json.dumps({"pid": os.getpid(), "started": time.time()}))
    assert bots.running(folder) is not None and bots.summary(folder)["status"] == "training"
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    (folder.root / bots.RUNNING).write_text(json.dumps({"pid": gone.pid, "started": time.time()}))
    assert bots.running(folder) is None, "a marker a crash left behind"
    assert not bots.pid_alive(0) and bots.pid_alive(os.getpid())


def test_charts_and_console_are_read_back(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "a")
    rows = "\n".join(f"{i * 100},{i},{1000 + i},{0.01 * i}" for i in range(1, 1001))
    folder.metrics.write_text("agent_steps,iteration,steps_per_second,reward_per_step\n" + rows + "\n")
    shown = charts.view(folder, 0, None, points=100)
    assert set(shown["series"]) == {"steps_per_second", "reward_per_step"}
    points = shown["series"]["reward_per_step"]
    assert len(points) == 100 and points[-1] == [100_000, 9.905], "at most 100, the last the newest 20 rows'"
    assert points[0] == [600, pytest.approx(0.06)], "the first stretch (rows 1 to 11): the mean of its rows"
    assert bots.newest(folder)["agent_steps"] == 100_000
    # Bytes, so the offsets are the same on Windows (whose text files end lines with \r\n).
    (folder.root / CONSOLE).write_bytes(b"one\ntwo\n")
    text, end = read_console(folder.root, 0)
    assert text == "one\ntwo\n" and end == 8
    with (folder.root / CONSOLE).open("ab") as f:
        f.write(b"three\r\n")
    assert read_console(folder.root, end) == ("three\n", 15), "Windows' line ends read as plain ones"
    (folder.root / CONSOLE).write_bytes(b"new\n")
    assert read_console(folder.root, 15) == ("new\n", 4), "a file made anew is read from its start"


def test_watch_plays_only_the_game_sizes_the_bot_can_read(tmp_path: Path) -> None:
    from argparse import Namespace

    from nitro.cli import _watch_settings
    from nitro.config import ConfigError

    folder = make_bot(tmp_path / "runs", "plain", TINY.replace("[env]\n", "[env]\nteam_size = 2\n"))
    assert _watch_settings(folder, saved(folder), Namespace(team_size=2)).env.team_size == 2
    with pytest.raises(ConfigError, match="reads 2v2 games only"):
        _watch_settings(folder, saved(folder), Namespace(team_size=1))
    padded = make_bot(
        tmp_path / "runs", "padded", TINY.replace("[env]\n", "[env]\nteam_size = 2\nobs_team_size = 3\n")
    )
    assert _watch_settings(padded, saved(padded), Namespace(team_size=3)).env.team_size == 3
    assert bots.summary(padded)["sizes"] == [1, 2, 3] and bots.summary(folder)["sizes"] == [2]


def saved(folder: RunFolder) -> dict[str, Any]:
    """What a save of `folder` remembers of its settings (enough for `load_settings` to check them)."""
    return {"settings": fixed_settings(folder.load_settings())}


def wait_for(check: Any, seconds: float, what: str) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if check():
            return
        time.sleep(0.3)
    raise AssertionError(f"waited {seconds:.0f} s for {what}")


@NEEDS_MESHES
def test_a_bot_is_started_stopped_with_a_save_and_restarted_by_apply(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    folder = make_bot(runs, "live")
    api = Api(ROOT, runs)
    try:
        assert api.start("live") == {"started": True}
        wait_for(lambda: bots.running(folder) is not None, 120, "training to start")
        wait_for(
            lambda: folder.metrics.is_file() and bots.newest(folder).get("iteration", 0) >= 2,
            180,
            "iterations",
        )
        assert api.home()["bots"][0]["status"] == "training"
        running = json.loads((folder.root / bots.RUNNING).read_text())
        assert running["job"] == api._jobs.get("live", "train").token, "its start is known by its token"
        assert api.start("live")["error"], "never two trainings of one bot"
        assert api.stop("live") == {"stopping": True}
        wait_for(lambda: bots.running(folder) is None, 180, "the save and stop")
        assert folder.complete_checkpoints(), "Stop saves first, as Ctrl+C once does"
        assert "Stop asked for from the dashboard" in read_console(folder.root, 0)[0]
        assert bots.summary(folder)["ended"]["how"] == "stopped", "and its page says so"
        saved_steps = int(folder.complete_checkpoints()[-1].name)

        assert api.start("live") == {"started": True}, "the stopped trainer's process may still be ending"
        wait_for(lambda: bots.running(folder) is not None, 120, "the second start")
        wait_for(lambda: bots.newest(folder).get("agent_steps", 0) > saved_steps, 180, "training on")
        assert api.stage("live", "ppo.policy_lr", "0.0002") == {"pending": {"ppo.policy_lr": 0.0002}}
        assert api.apply("live").items() >= {"applied": 1, "restarting": True}.items()
        first_pid = json.loads((folder.root / bots.RUNNING).read_text())["pid"]
        wait_for(
            lambda: (info := bots.running(folder)) is not None and info["pid"] != first_pid,
            300,
            "the restart with the change",
        )
        assert folder.load_settings().ppo.policy_lr == 0.0002
        assert len(folder.complete_checkpoints()) >= 2, "it saved before the restart"
        assert "Starting again with the changes" in read_console(folder.root, 0)[0], "the trainer did it"
        assert json.loads((folder.root / bots.APPLY_RESTART).read_text())["restarted"], "and said so"

        # Stop right after Apply: it saves and stops, and does not start again.
        wait_for(lambda: bots.newest(folder).get("iteration", 0) >= 1, 180, "training after the restart")
        starts = read_console(folder.root, 0)[0].count("$ nitro resume")
        assert api.stage("live", "ppo.policy_lr", "0.0003")["pending"]
        assert api.apply("live").items() >= {"applied": 1, "restarting": True}.items()
        assert api.stop("live") == {"stopping": True}
        wait_for(lambda: bots.running(folder) is None, 180, "the stop")
        time.sleep(6)
        assert bots.running(folder) is None
        assert read_console(folder.root, 0)[0].count("$ nitro resume") == starts, "not started again"
        assert api.home()["bots"][0]["status"] == "stopped" and "applying" not in api.home()["bots"][0]
    finally:
        if bots.running(folder) is not None:
            api.stop("live")
            wait_for(lambda: bots.running(folder) is None, 180, "the last stop")


@NEEDS_MESHES
def test_another_brain_before_the_first_save_begins_the_bot_anew(tmp_path: Path) -> None:
    """It was saved with the old network and could not start again with the new settings."""
    folder = make_bot(tmp_path / "runs", "young")
    api = Api(ROOT, tmp_path / "runs")

    def trains() -> bool:
        return folder.metrics.is_file() and bots.newest(folder).get("iteration", 0) >= 2

    try:
        api.start("young")
        wait_for(trains, 180, "iterations")
        assert api.stage("young", "model.policy", "24")["pending"]
        first_pid = json.loads((folder.root / bots.RUNNING).read_text())["pid"]
        assert api.apply("young")["restarting"]
        wait_for(
            lambda: (info := bots.running(folder)) is not None and info["pid"] != first_pid,
            300,
            "the start with the other brain",
        )
        assert not folder.complete_checkpoints(), "no save that fits no settings"
        assert "it begins again from the start" in read_console(folder.root, 0)[0]
        wait_for(trains, 180, "training from the start")
        api.stage("young", "model.value", "24")
        api.stop("young")
        wait_for(lambda: bots.running(folder) is None, 180, "the stop")
        save = folder.load_latest()
        assert save is not None and folder.load_settings(save).model.policy == (24,)
        assert "has made its first save since" in api.apply("young")["error"], "the late change is refused"
    finally:
        if bots.running(folder) is not None:
            api.stop("young")
            wait_for(lambda: bots.running(folder) is None, 180, "the last stop")


@NEEDS_MESHES
@pytest.mark.parametrize("auto_restart", [False, True])
def test_stop_while_a_bot_is_starting_is_not_refused_and_it_does_not_train(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, auto_restart: bool
) -> None:
    """The page shows Stop while a trainer loads; pressed then, it said the bot was not training, and the bot
    trained on."""
    for folder_of_start_ups in ("XDG_CONFIG_HOME", "APPDATA"):  # never this computer's own
        monkeypatch.setenv(folder_of_start_ups, str(tmp_path / "start-ups"))
    runs = tmp_path / "runs"
    folder = make_bot(
        runs, "live", TINY.replace("[run]\n", f"[run]\nauto_restart = {str(auto_restart).lower()}\n")
    )
    api = Api(ROOT, runs)
    try:
        assert api.start("live") == {"started": True}
        assert api.home()["bots"][0]["status"] == "starting"
        assert api.stop("live") == {"stopping": True}
        assert api.home()["bots"][0]["stopping"] is True
        job = api._jobs.get("live", "train")
        assert job is not None
        wait_for(lambda: job.done, 120, "the start to end")
        assert job.code == 0 and not folder.complete_checkpoints() and bots.running(folder) is None
        assert "it did not train" in read_console(folder.root, 0)[0]
        shown = api.home()["bots"][0]
        assert shown["status"] in ("new", "stopped") and "stopping" not in shown
        assert not (folder.root / bots.STOP_REQUEST).exists(), "the next start is not stopped by it"
        (folder.root / bots.STOP_REQUEST).write_text("stop 0123\n", encoding="utf-8")  # an older start's
        assert api.start("live") == {"started": True}
        wait_for(lambda: bots.running(folder) is not None, 120, "the next start trains")
    finally:
        if bots.running(folder) is not None:
            api.stop("live")
            wait_for(lambda: bots.running(folder) is None, 180, "the last stop")


def test_the_page_runs_on_the_python_side_with_no_errors(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    from nitro.dashboard.app import page

    runs = tmp_path / "runs"
    make_bot(runs, "shown", saves=1)
    api = Api(ROOT, runs)
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = browser.new_page()
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
            tab.add_init_script(
                "window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});"
            )
            tab.goto("about:blank")
            tab.set_content(page(api))
            tab.click(".botcard")
            tab.click("[data-tab=settings]")
            tab.fill("#f-ppo-policy_lr", "0.0002")
            tab.keyboard.press("Enter")
            tab.wait_for_selector("#pending:not([hidden])")
            assert api.bot("shown")["pending"] == {"ppo.policy_lr": 0.0002}, (
                "the page staged it, nothing more"
            )
            tab.fill("#f-env-tick_skip", "abc")
            tab.keyboard.press("Enter")
            tab.wait_for_selector("text=is not a whole number")
            tab.click("[data-act=apply]")
            tab.click("[data-act=apply-go]")
            tab.wait_for_selector("#pending", state="hidden")  # the refused one was named in the dialog
            assert tab.input_value("#f-env-tick_skip") != "abc", "its box shows the value the bot has"
            assert RunFolder(runs / "shown").load_settings().ppo.policy_lr == 0.0002
        finally:
            browser.close()
    assert errors == []


def test_no_window_call_has_a_name_the_window_keeps_for_itself() -> None:
    """pywebview's WebView2 window takes a call named `console` as its own console forwarding (and its
    `_pywebview...` names): a method of that name never got its answer on Windows."""
    public = [name for name in dir(Api) if not name.startswith("_") and callable(getattr(Api, name))]
    assert "console_text" in public and "console" not in public
    page_calls = page_source()
    assert 'call("console"' not in page_calls and "pywebview" not in " ".join(public).lower()


def test_popups_stay_open_on_clicks_inside_and_closed_once_closed(tmp_path: Path) -> None:
    """Clicking anything in a popup once closed it (the backdrop took every click inside). And the new-bot
    form, closed before its settings list came back, opened again. Real clicks here, not fill(), which sends
    none. (What is typed in the new-bot wizard outliving its redraws: tests/test_dashboard_home.py.)"""
    sync_api = playwright_or_skip()
    from nitro.dashboard.app import page

    runs = tmp_path / "runs"
    make_bot(runs, "shown", saves=1)
    api = Api(ROOT, runs)
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = browser.new_page(viewport={"width": 1300, "height": 850})
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
            # With __slow set, the settings list answers a second late, as the bridge can on Windows.
            tab.add_init_script(
                "window.__testApi = new Proxy({}, {get: (t, m) => (...a) => m === 'settings_sources' && "
                "window.__slow ? new Promise(r => setTimeout(r, 1000)).then(() => window.__py(m, a)) : "
                "window.__py(m, a)});"
            )
            tab.goto("about:blank")
            tab.set_content(page(api))
            tab.click("#band [data-go=rlbot]")
            tab.wait_for_selector(".modal")
            for target in (".modal h2", ".modal .banner", ".modal b >> nth=0"):
                tab.click(target)
                assert tab.is_visible(".modal"), f"a click on {target} closed the popup"
            box = tab.locator(".modal .banner").bounding_box()
            assert box is not None
            tab.mouse.move(box["x"] + 5, box["y"] + 5)
            tab.mouse.down()
            tab.mouse.move(5, 5)
            tab.mouse.up()
            assert tab.is_visible(".modal"), "a drag from inside the popup to the backdrop is no click on it"
            tab.mouse.click(5, 5)
            tab.wait_for_selector(".modal", state="detached")

            tab.evaluate("window.__slow = true")
            tab.click("[data-act=newbot] >> nth=0")
            tab.click("[data-act=wiz-cancel]")
            tab.wait_for_selector(".botcard")
            tab.wait_for_timeout(1600)
            assert tab.is_visible(".botcard") and not tab.is_visible("#wizard"), (
                "a new-bot form left before its list came back stays closed"
            )
        finally:
            browser.close()
    assert errors == []


def test_one_trainer_a_bot_and_a_start_under_way_refuses_another(tmp_path: Path) -> None:
    """A double click on Start ran two trainers of one bot; their saves deleted each other's."""
    folder = make_bot(tmp_path / "runs", "solo")
    me = {"pid": os.getpid(), "started": time.time()}
    assert bots.claim(folder, me) and not bots.claim(folder, me), "the second is refused"
    (folder.root / bots.RUNNING).write_text(json.dumps({"pid": 2**22 + 7, "started": 0}), encoding="utf-8")
    old = time.time() - 60
    os.utime(folder.root / bots.RUNNING, (old, old))
    assert bots.claim(folder, me), "a file left by a trainer that ended is taken over"
    (folder.root / bots.RUNNING).write_text(json.dumps({"pid": 2**22 + 7, "started": 0}), encoding="utf-8")
    assert bots.claim(folder, me), "also at once (a trainer killed in its first seconds)"
    (folder.root / bots.RUNNING).write_text("", encoding="utf-8")
    assert not bots.claim(folder, me), "a file being written by a trainer starting this moment"
    (folder.root / bots.RUNNING).unlink()

    api = Api(ROOT, tmp_path / "runs")
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        from nitro.dashboard.jobs import Job

        api._jobs._jobs[("solo", "train")] = Job(
            "solo", "train", [], folder.root / CONSOLE, sleeper, token="tok"
        )
        assert "is starting already" in api.start("solo")["error"], "a second click while it loads"
        assert api.home()["bots"][0]["status"] == "starting"
        # On Windows the trainer is a child of the started process (the venv's python.exe starts the real
        # one): its running.json has another pid, and the start's token tells it is this job's.
        marker = folder.root / bots.RUNNING
        marker.write_text(
            json.dumps({"pid": os.getpid(), "started": time.time(), "job": "tok"}), encoding="utf-8"
        )
        assert "already training" in api.start("solo")["error"]
        marker.unlink()  # stopped: saved and gone, its process only ending
        assert api._busy("solo") == "", "a Start right after a Stop is not taken for one under way"
    finally:
        sleeper.kill()
        sleeper.wait()


def test_a_live_game_stopped_from_the_window_is_not_reported_as_failed(tmp_path: Path) -> None:
    """Stop the live game ended its process with a non-zero code, so the page said it did not
    work. One stopped from the window is done; one that ends by itself with an error still failed."""
    from nitro.dashboard.jobs import Job

    folder = make_bot(tmp_path / "runs", "lively")
    api = Api(ROOT, tmp_path / "runs")
    for stopped_here in (True, False):
        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        api._jobs._jobs[("lively", "live")] = Job("lively", "live", [], folder.root / CONSOLE, sleeper)
        if stopped_here:
            assert api.stop_job("lively", "live") == {"stopped": True}
        else:
            sleeper.terminate()
        sleeper.wait()
        assert api.job("lively", "live")["state"] == ("done" if stopped_here else "failed")


def test_the_dashboard_does_not_load_pytorch() -> None:
    """The dashboard's process held 1.4 GB, most of it PyTorch's (with CUDA), which it never
    needs to show bots; a checkpoint is read or written by the trainer."""
    code = "import sys, nitro.dashboard.api, nitro.dashboard.app; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_waiting_changes_outlive_the_window(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    make_bot(runs, "kept")
    api = Api(ROOT, runs)
    assert api.stage("kept", "ppo.policy_lr", "0.0002") == {"pending": {"ppo.policy_lr": 0.0002}}
    again = Api(ROOT, runs)  # the window closed and opened again
    assert again.bot("kept")["pending"] == {"ppo.policy_lr": 0.0002}
    assert again.home()["bots"][0]["pending_count"] == 1
    again.discard("kept")
    assert Api(ROOT, runs).bot("kept")["pending"] == {}


def test_values_the_window_cannot_take_are_refused_plainly(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    make_bot(runs, "strict")
    api = Api(ROOT, runs)
    assert "it needs a value" in api.stage("strict", "model.policy", "")["error"], "no line silently dropped"
    assert "without commas" in api.stage("strict", "model.policy", "1,024, 1,024")["error"]
    assert api.stage("strict", "model.policy", "64,64")["pending"]["model.policy"] == [64, 64]
    for bad in ("inf", "1e999", "nan"):
        assert "finite" in api.stage("strict", "ppo.epochs", bad)["error"], bad
    item = {"kind": "path", "nullable": True}
    assert edits.convert(item, '"D:\\\\My replays"') == "D:\\\\My replays", "Copy as path's quotes go"
    from nitro.dashboard.safe import finite as _finite

    assert _finite({"a": [float("inf"), 1.5], "b": float("nan")}) == {"a": [None, 1.5], "b": None}


def test_metrics_are_read_from_where_the_last_read_stopped(tmp_path: Path) -> None:
    """Every refresh read the whole metrics.csv (hundreds of MB after a day: seconds and GB)."""
    folder = make_bot(tmp_path / "runs", "long")
    header = "agent_steps,iteration,steps_per_second,reward_per_step,paid_abs_touch,paid_touch,raw_touch,x\n"
    rows = "100,1,10,0.5,0.1,0.1,1,x\n200,2,10,0.6,0.1,0.1,1,y\n"
    folder.metrics.write_text(header + rows, encoding="utf-8")
    first = bots.metrics(folder)
    assert first.count == 2 and "x" not in first.columns and bots.newest(folder)["reward_per_step"] == 0.6
    read = first.offset
    with folder.metrics.open("a", encoding="utf-8") as out:
        out.write("300,3,10,0.7,0.2,-0.2,1,z\n400,4,1")  # the last line still being written
    grown = bots.metrics(folder)
    assert grown is first and grown.count == 3 and grown.offset > read, "only the new whole line was read"
    points = charts.view(folder, 0, ["reward_per_step"])["series"]["reward_per_step"]
    assert points == [[100, 0.5], [200, 0.6], [300, 0.7]]
    shares = dashboard_rewards.shares(folder, 15.0)
    assert shares["rewards"][0]["label"] == "touch" and shares["agent_steps"] == 200
    folder.metrics.unlink()
    folder.metrics.write_text(header + "100,1,10,0.9,0.1,0.1,1,x\n", encoding="utf-8")  # anew on a resume
    assert bots.metrics(folder).count == 1 and bots.newest(folder)["reward_per_step"] == 0.9


def test_the_page_keeps_what_is_typed_and_says_what_is_wrong(tmp_path: Path) -> None:
    """A note being written was erased by the 5-second refresh; a bot whose settings file has a
    mistake showed an empty Settings tab; waiting changes on another bot were invisible."""
    sync_api = playwright_or_skip()
    from nitro.dashboard.app import page

    runs = tmp_path / "runs"
    make_bot(runs, "shown", saves=1)
    make_bot(runs, "broken", TINY.replace("seed = 3", 'seed = "three"'))
    api = Api(ROOT, runs)
    api.stage("shown", "ppo.policy_lr", "0.0002")
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = browser.new_page(viewport={"width": 1300, "height": 850})
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
            tab.add_init_script(
                "window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});"
            )
            tab.goto("about:blank")
            tab.set_content(page(api))
            tab.wait_for_selector("#main [data-bot] >> text=1 waiting")
            assert tab.evaluate("pct(0.997)") == "99.7%" and tab.evaluate("pct(0.5)") == "50%"
            open_bot(tab, "shown")
            tab.wait_for_selector("body.has-pending"), "the toasts move up off the Apply bar"
            tab.click("[data-tab=notes]")
            tab.click("#botnote")
            tab.keyboard.type("half a thought")
            tab.click("h1")  # the box loses the focus, as when the window refreshes
            tab.evaluate("refreshBot()")
            tab.click("[data-tab=overview]")
            tab.click("[data-tab=notes]")
            assert tab.input_value("#botnote") == "half a thought", "a note being written outlives redraws"
            open_bot(tab, "broken")
            tab.click("[data-tab=settings]")
            tab.wait_for_selector("text=The settings file has a mistake")
            assert tab.is_visible("#tab [data-do*=open_settings_file]")
        finally:
            browser.close()
    assert errors == []


def test_a_start_again_after_apply_that_fails_is_shown_and_does_not_lock_start(tmp_path: Path) -> None:
    """'restarting' could stay forever with Start greyed out when the start-again did not happen."""
    runs = tmp_path / "runs"
    folder = make_bot(runs, "b")
    api = Api(ROOT, runs)
    api._applying["b"] = {"text": "Saving, then starting again with the changes", "at": time.time() - 5}
    assert api.home()["bots"][0]["applying"] and api._busy("b"), "while it saves"
    outcome = {"at": time.time(), "restarted": False, "why": "it stopped with a problem"}
    (folder.root / bots.APPLY_RESTART).write_text(json.dumps(outcome))
    bot = api.home()["bots"][0]
    assert "did not start again: it stopped with a problem" in bot["restart_problem"]
    assert "applying" not in bot and api._busy("b") == "", "Start can be pressed again"
    # It started again, but that start ended before training: told once the grace time is over.
    api._applying["b"] = {"text": "Saving, then starting again with the changes", "at": time.time() - 5}
    outcome = {"at": time.time() - dashboard_api.RESTART_GRACE - 1, "restarted": True}
    api._applying["b"]["at"] = outcome["at"] - 5
    (folder.root / bots.APPLY_RESTART).write_text(json.dumps(outcome))
    assert "that start ended before training" in api.home()["bots"][0]["restart_problem"]


def test_a_trainer_started_by_the_one_before_waits_for_it_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """The new trainer must not load the graphics card while the old one still holds its memory."""
    from nitro import cli
    from nitro.dashboard.jobs import AFTER_PID

    old = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2)"])
    monkeypatch.setenv(AFTER_PID, str(old.pid))
    began = time.monotonic()
    cli._wait_for_previous_trainer()
    assert time.monotonic() - began >= 1.0 and old.poll() is not None
    assert AFTER_PID not in os.environ, "only the first start waits"


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc (Linux)")
def test_an_ended_process_its_parent_has_not_collected_is_not_running() -> None:
    """On Linux an ended child stays a zombie until collected; it must not count as running."""
    ended = subprocess.Popen([sys.executable, "-c", "pass"])
    deadline = time.time() + 10
    while time.time() < deadline and Path(f"/proc/{ended.pid}/stat").read_text().split()[2] != "Z":
        time.sleep(0.05)
    assert not bots.pid_alive(ended.pid), "ended, not yet collected"
    ended.wait()


def test_a_decimal_comma_is_refused_not_read_as_a_thousands_comma(tmp_path: Path) -> None:
    config = parse_toml(TINY, NitroConfig, file=tmp_path / "t.toml", base_dir=ROOT)
    found = items(describe.describe(config, TINY, locked=False))
    for typed in ("0,0003", "2,5", "1,5e-4", "0,500"):
        with pytest.raises(edits.EditError, match="dot"):
            edits.convert(found["ppo.policy_lr"], typed)  # read as 3, 25... before
    with pytest.raises(edits.EditError, match="dot"):
        edits.convert(found["ppo.steps_per_iteration"], "100,00")
    assert edits.convert(found["ppo.steps_per_iteration"], "100,000") == 100_000
    assert edits.convert(found["ppo.steps_per_iteration"], "1,000,000") == 1_000_000
    assert edits.convert(found["ppo.discount_half_life"], "1,000.5") == 1000.5
    assert edits.convert(found["run.seed"], "9007199254740993") == 9007199254740993, "every digit kept"


def test_a_list_emptied_in_its_box_says_how_to_write_none(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    make_bot(runs, "lists")
    api = Api(ROOT, runs)
    for path in ("env.ball_prediction", "pretrain.replays"):
        error = api.stage("lists", path, "")["error"]
        assert "it needs a value" in error and "[]" in error, error  # the way to switch it off is said
        assert "error" not in api.stage("lists", path, "[]"), "[] taken (the file's value: nothing waits)"


def test_a_refused_value_stays_with_its_own_bot(tmp_path: Path) -> None:
    """A value refused in one bot's Settings tab showed in the same box of the next bot opened, without
    the reason, as if it were that bot's."""
    sync_api = playwright_or_skip()
    from nitro.dashboard.app import page

    runs = tmp_path / "runs"
    make_bot(runs, "one")
    make_bot(runs, "two")
    api = Api(ROOT, runs)
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = browser.new_page()
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
            tab.add_init_script(
                "window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});"
            )
            tab.goto("about:blank")
            tab.set_content(page(api))
            open_bot(tab, "one")
            tab.click("[data-tab=settings]")
            tab.fill("#f-env-tick_skip", "abc")
            tab.keyboard.press("Enter")
            tab.wait_for_selector("text=is not a whole number")
            open_bot(tab, "two")
            tab.click("[data-tab=settings]")
            shown = str(items(api.bot("two")["settings"])["env.tick_skip"]["value"])
            assert tab.input_value("#f-env-tick_skip") == shown, "two's own value, not one's refused one"
        finally:
            browser.close()
    assert errors == []


def test_waiting_start_changes_count_on_its_row(tmp_path: Path) -> None:
    """A bot with only game-start changes waiting showed none in its row of the Bots page, whose Start button
    then said to apply or discard the waiting changes first."""
    runs = tmp_path / "runs"
    make_bot(runs, "starts")
    api = Api(ROOT, runs)
    api.stage_starts("starts", [])
    assert api.bot("starts")["start_changes"] == ["kickoff: removed"]
    assert api.home()["bots"][0]["pending_count"] == 1


def test_a_setting_typed_back_to_its_value_waits_for_nothing(tmp_path: Path) -> None:
    """Typing a setting back to what the file holds kept a change waiting, so Apply restarted a training
    bot for nothing."""
    runs = tmp_path / "runs"
    make_bot(runs, "same")
    api = Api(ROOT, runs)
    assert api.stage("same", "env.tick_skip", "5")["pending"] == {"env.tick_skip": 5}
    assert api.stage("same", "env.tick_skip", "4")["pending"] == {}
    assert api.stage("same", "ppo.policy_lr", "0.0003")["pending"] == {}, "3e-4 in the file"
    assert api.stage("same", "run.deterministic", False)["pending"] == {}, "its default, not written"
    assert api.bot("same")["pending"] == {} and api.home()["bots"][0]["pending_count"] == 0


def test_a_note_being_written_stays_with_its_own_bot(tmp_path: Path) -> None:
    """A note typed in one bot and another bot opened within the second it takes to save showed up in the
    other bot's Notes, and typing there cancelled the first bot's save: its note was lost."""
    sync_api = playwright_or_skip()
    from nitro.dashboard.app import page

    runs = tmp_path / "runs"
    make_bot(runs, "one")
    make_bot(runs, "two")
    api = Api(ROOT, runs)
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = browser.new_page()
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
            tab.add_init_script(
                "window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});"
            )
            tab.goto("about:blank")
            tab.set_content(page(api))
            open_bot(tab, "one")
            tab.click("[data-tab=notes]")
            tab.click("#botnote")
            tab.keyboard.type("for one")
            open_bot(tab, "two")  # before the note has saved itself
            tab.click("[data-tab=notes]")
            assert tab.input_value("#botnote") == "", "one's note is not two's"
            tab.click("#botnote")
            tab.keyboard.type("for two")
            tab.wait_for_selector("[data-note-state=bot] >> text=Saved")
            tab.wait_for_timeout(500)
            assert api.bot("one")["notes"] == {"bot": "for one"}, "one's note saved"
            assert api.bot("two")["notes"] == {"bot": "for two"}
        finally:
            browser.close()
    assert errors == []


def test_a_limit_is_said_in_plain_digits(tmp_path: Path) -> None:
    """A refused value's limit read 'the smallest allowed is 1e+06'."""
    runs = tmp_path / "runs"
    make_bot(runs, "limits")
    api = Api(ROOT, runs)
    assert (
        "the smallest allowed is 1,000,000" in api.stage("limits", "selfplay.snapshot_steps", "500")["error"]
    )
    assert "the smallest allowed is 1e-08" in api.stage("limits", "replay_mix.lr", "0")["error"]
    assert "the smallest allowed is 1" in api.stage("limits", "env.num_arenas", "0")["error"]


def test_a_new_bot_never_takes_the_waiting_changes_of_a_bot_deleted_outside(tmp_path: Path) -> None:
    """A bot's folder deleted outside the dashboard left its waiting changes kept; a new bot of its name then
    showed them as its own, and Apply would have written them into it."""
    import shutil

    runs = tmp_path / "runs"
    make_bot(runs, "source")
    for name in ("copied", "renamed"):
        gone = make_bot(runs, name)
        api = Api(ROOT, runs)
        api.stage(name, "ppo.policy_lr", "0.0002")
        api.stage_starts(name, [])
        shutil.rmtree(gone.root)
    api = Api(ROOT, runs)
    assert api.copy_bot("source", "copied", False)["made"] == "copied"
    make_bot(runs, "other")
    assert api.rename_bot("other", "renamed")["renamed"] == "renamed"
    for name in ("copied", "renamed"):
        shown = api.bot(name)
        assert (shown["pending"], shown["start_changes"]) == ({}, []), name
