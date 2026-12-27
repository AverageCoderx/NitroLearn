"""The ready-trained bot that comes with NitroLearn (nitro.ready_bot): adding it, what hides it and what is
refused. A tiny made-up one stands in for the file in configs/ready-bots; the last tests read that file, once
it is there."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import torch

from browser import open_chromium, playwright_or_skip
from nitro import pack, ready_bot, update
from nitro.config import load_config
from nitro.config.loader import parse_toml
from nitro.config.schema import NitroConfig
from nitro.dashboard.api import Api
from nitro.runs import RunFolder, fixed_settings
from nitro.surgery import widen_run
from test_dashboard import ROOT, make_bot
from test_dashboard_home import opened, quiet, refresh

MESHES = Path(os.environ.get("NITRO_TEST_MESHES", ROOT / "collision_meshes"))
NEEDS_MESHES = pytest.mark.skipif(not (MESHES / "soccar").is_dir(), reason=f"no collision meshes in {MESHES}")
STARTER = ROOT / "configs" / "presets" / "1v1_starter.toml"
SHIPPED = (ready_bot.FILE, ready_bot.CARD)
NEEDS_THE_BOT = pytest.mark.skipif(
    not ready_bot.FILE.is_file(), reason="no ready-trained bot comes with it yet"
)


def small(text: str, networks: bool = True) -> str:
    """The starter's settings with a few games at a time, and tiny networks."""
    text = re.sub(r"(?m)^num_arenas = .*\n", "", text)
    text = text.replace("\n[env]\n", "\n[env]\nnum_arenas = 4\nthreads = 2\n", 1)
    text = re.sub(r"(?m)^steps_per_iteration = [\d_]+", "steps_per_iteration = 320", text)
    return re.sub(r"(?m)^(policy|value) = \[.*?\]", r"\1 = [16]", text) if networks else text


def made_up(folder: Path, seed: int = 0) -> tuple[Path, dict[str, torch.Tensor]]:
    """A pack of the 1v1 starter with tiny networks of random weights, and those weights."""
    from nitro.gigalearn_import import imported_state, write_run
    from nitro.learner import Learner
    from nitro.model import build_networks

    text = small(STARTER.read_text(encoding="utf-8"))
    config = parse_toml(text, NitroConfig, file=Path("settings.toml"), base_dir=folder)
    assert config.model.policy == (16,) and config.env.num_arenas == 4
    torch.manual_seed(seed)
    model = build_networks(config, 148, 90)
    learner = Learner(model, config.ppo, 0.995, torch.device("cpu"), fp16=False).state_dict()
    state = imported_state(learner, config, 1000, 0, {})
    del state["imported"]
    state["started_from"] = ready_bot.STARTED_FROM
    run = write_run(folder, ready_bot.RUN, text, config, state, [])
    (run / "imported.txt").unlink()
    out, notes = pack.pack(run, folder / ready_bot.FILE.name)
    assert notes == []
    return out, model.state_dict()


@pytest.fixture
def ours(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, torch.Tensor]:
    """The made-up bot in place of the one that ships; its weights."""
    folder = tmp_path / "ready-bots"
    folder.mkdir()
    file, weights = made_up(folder)
    card = {
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "goals": {"chaser": 0.971, "goalie": 0.9},
    }
    (folder / ready_bot.CARD.name).write_text(json.dumps(card), encoding="utf-8")
    monkeypatch.setattr(ready_bot, "FILE", file)
    monkeypatch.setattr(ready_bot, "CARD", folder / ready_bot.CARD.name)
    return weights


@pytest.fixture
def none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A NitroLearn without a ready-trained bot."""
    monkeypatch.setattr(ready_bot, "FILE", tmp_path / "nothing" / ready_bot.FILE.name)
    monkeypatch.setattr(ready_bot, "CARD", tmp_path / "nothing" / ready_bot.CARD.name)


# ---------- adding it ----------
def test_it_becomes_a_bot_of_the_users_own_with_its_networks(
    tmp_path: Path, ours: dict[str, torch.Tensor]
) -> None:
    api = Api(ROOT, tmp_path / "runs")
    shown = api.home()["ready_bot"]
    assert shown["name"] == ready_bot.NAME and not shown["bot"]
    said = " ".join(ready_bot.about())
    assert "97% of the goals against a scripted ball chaser and 90%" in said and "real players" in said
    assert api.add_ready_bot() == {"unpacked": ready_bot.NAME, "notes": [], "rust": []}
    state = RunFolder(tmp_path / "runs" / ready_bot.NAME).load_latest()
    assert state is not None and state["agent_steps"] == 1000
    assert all(torch.equal(state["learner"]["model"][name], value) for name, value in ours.items())
    bot = api.bot(ready_bot.NAME)
    assert bot["saves"] == 1 and not bot.get("problem")
    assert bot["start"]["chip"] == f"Started from {ready_bot.STARTED_FROM}"


def test_training_on_never_pushes_out_the_save_it_came_with(
    tmp_path: Path, ours: dict[str, torch.Tensor]
) -> None:
    card = json.loads(ready_bot.CARD.read_text(encoding="utf-8")) | {"steps": 1000}
    ready_bot.CARD.write_text(json.dumps(card), encoding="utf-8")
    api, runs = Api(ROOT, tmp_path / "runs"), tmp_path / "runs"
    api.add_ready_bot()
    folder = RunFolder(runs / ready_bot.NAME)
    first = folder.checkpoints / f"{1000:012d}"
    assert RunFolder.kept_words(first) == "as it came with NitroLearn"
    later = [folder.checkpoints / f"{steps:012d}" for steps in range(2000, 12000, 1000)]
    assert first not in RunFolder._surplus([first, *later], 5, 0) and later[0] in RunFolder._surplus(
        [first, *later], 5, 0
    )
    folder.keep_save(1000, None)
    ready_bot.keep_original(folder)
    assert RunFolder.kept_words(first) is not None, "one added by an earlier NitroLearn, at its next start"
    other = make_bot(runs, "mine", saves=1)
    ready_bot.keep_original(other)
    assert RunFolder.kept_words(other.checkpoints / f"{1000:012d}") is None, "nobody else's bot is touched"


def test_its_button_goes_while_it_is_in_the_garage_whatever_it_is_called(
    tmp_path: Path, ours: dict[str, torch.Tensor]
) -> None:
    api = Api(ROOT, tmp_path / "runs")
    make_bot(tmp_path / "runs", "another")
    api.add_ready_bot()
    assert api.home()["ready_bot"]["bot"] == ready_bot.NAME
    assert api.rename_bot(ready_bot.NAME, "sparring") == {"renamed": "sparring"}
    assert api.home()["ready_bot"]["bot"] == "sparring"
    assert "error" not in api.delete_bot("sparring")
    assert api.home()["ready_bot"]["bot"] == "", "deleted: it can be added again"


def test_a_bot_of_its_name_is_never_overwritten(tmp_path: Path, ours: dict[str, torch.Tensor]) -> None:
    api, runs = Api(ROOT, tmp_path / "runs"), tmp_path / "runs"
    mine = make_bot(runs, ready_bot.NAME)
    asked = api.add_ready_bot()
    assert asked["exists"] == ready_bot.NAME and asked["free"] == f"{ready_bot.NAME}-2"
    text = mine.settings.read_text(encoding="utf-8")
    added = api.unpack_bot(asked["path"], False, asked["free"])
    assert added["unpacked"] == asked["free"] and mine.settings.read_text(encoding="utf-8") == text
    replaced = api.unpack_bot(asked["path"], True)
    assert replaced["unpacked"] == ready_bot.NAME, "under its own name, not the pack's"
    kept = list((runs / ".deleted").iterdir())
    assert len(kept) == 1 and (kept[0] / "settings.toml").read_text(encoding="utf-8") == text


def test_new_bot_from_this_one_and_a_wider_network_work_on_it(
    tmp_path: Path, ours: dict[str, torch.Tensor]
) -> None:
    """Its pack carries no files its settings read, so the folder run.json names for them is not there."""
    runs = tmp_path / "runs"
    api = Api(ROOT, runs)
    api.add_ready_bot()
    assert api.copy_bot(ready_bot.NAME, "my-bot", True) == {"made": "my-bot", "notes": []}
    copy = RunFolder(runs / "my-bot")
    start = copy.load_settings().start_from
    assert (start.enabled, start.run, start.at) == (True, ready_bot.NAME, 1000)
    assert api.bot("my-bot")["start_word"].startswith(f"Start from {ready_bot.NAME} ")
    assert api.copy_bot("my-bot", "again", False)["made"] == "again", "nor in a copy of it"

    widen_run(runs, ready_bot.NAME, 2, "wide")
    wide = RunFolder(runs / "wide")
    state = wide.load_latest()
    assert state is not None and state["agent_steps"] == 1000
    assert wide.load_settings(state).model.policy == (32,)
    shutil.rmtree(runs / ready_bot.NAME)
    for made in (copy, wide):  # neither reads its settings by way of the first one's folder
        told = json.loads(made.info.read_text(encoding="utf-8"))
        assert Path(told["settings_dir"]).is_relative_to(made.root)
        made.load_settings()


def test_only_our_own_file_hides_the_note_about_another_version(
    tmp_path: Path, ours: dict[str, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pack, "settings_fingerprint", lambda: "a later release")
    api = Api(ROOT, tmp_path / "runs")
    assert api.add_ready_bot()["notes"] == []
    theirs = tmp_path / "bot.nitropack.zip"
    theirs.write_bytes(ready_bot.FILE.read_bytes())
    assert api.unpack_bot(str(theirs))["notes"] == [pack.OTHER_CODE]


@pytest.mark.usefixtures("none")
def test_without_the_file_there_is_nothing_to_see(tmp_path: Path) -> None:
    api = Api(ROOT, tmp_path / "runs")
    assert api.home()["ready_bot"] is None
    assert "missing or damaged" in api.add_ready_bot()["error"]
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("how", ["changed", "cut", "no card"])
def test_a_damaged_file_adds_nothing(tmp_path: Path, ours: dict[str, torch.Tensor], how: str) -> None:
    data = bytearray(ready_bot.FILE.read_bytes())
    data[len(data) // 2] ^= 1
    if how == "no card":
        ready_bot.CARD.unlink()
    else:
        ready_bot.FILE.write_bytes(data if how == "changed" else data[: len(data) // 2])
    api = Api(ROOT, tmp_path / "runs")
    assert api.home()["ready_bot"]["bot"] == "", "the button stays, and says what is wrong"
    assert "update NitroLearn" in api.add_ready_bot()["error"]
    assert not [p for p in (tmp_path / "runs").glob("*") if p.name != ".dashboard"]


def test_no_damage_to_the_file_takes_the_garage_page_down(
    tmp_path: Path, ours: dict[str, torch.Tensor]
) -> None:
    """The page's list of bots comes with what it shows of this one. Every byte of the part it reads (what
    the pack says about itself, and the zip's index) is damaged in turn."""
    whole = ready_bot.FILE.read_bytes()
    with zipfile.ZipFile(ready_bot.FILE) as zipped:
        read = zipped.getinfo(pack.MANIFEST).header_offset
    for at in range(read, len(whole)):
        data = bytearray(whole)
        data[at] ^= 0x21
        ready_bot.FILE.write_bytes(data)
        shown = ready_bot.view(tmp_path / "runs")
        assert shown is not None and shown["bot"] == "", at
    ready_bot.FILE.write_bytes(whole[:-1] + bytes([whole[-1] ^ 0x21]))
    assert "update NitroLearn" in Api(ROOT, tmp_path / "runs").add_ready_bot()["error"]


def test_an_update_brings_the_file_to_everyone() -> None:
    kept = update.Kept.read(ROOT / ".gitignore")
    for file in SHIPPED:
        assert not kept.covers(file.relative_to(ROOT).as_posix()), (
            f"{file.name} would count as the user's own"
        )
    assert kept.covers(f"configs/ready-bots/bot{pack.SUFFIX}"), (
        "why it is not named like the packs users make"
    )


def test_its_name_is_written_in_one_place() -> None:
    """So it can be changed in one line, and once in the release check, which lets only this name through. The
    website and the pack are free to say it."""
    check = {"tools/release_scrub.py", "tests/test_release_scrub.py"}
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True)
    if listed.returncode != 0:
        pytest.skip("not a git checkout")
    names = {ready_bot.TITLE.lower().encode(), ready_bot.NAME.lower().encode()}
    found = [
        name
        for name in listed.stdout.split("\0")
        if name.endswith((".py", ".js", ".md", ".toml", ".css", ".html", ".json"))
        and not name.startswith("site/")
        and name not in check
        and any(n in (ROOT / name).read_bytes().lower() for n in names)
    ]
    assert found == ["python/nitro/ready_bot.py"]


@NEEDS_MESHES
def test_it_trains_on_starts_other_bots_and_becomes_an_rlbot_bot(
    tmp_path: Path, ours: dict[str, torch.Tensor]
) -> None:
    runs = tmp_path / "runs"
    assert "error" not in Api(ROOT, runs).add_ready_bot()
    train_on_and_export(runs, tmp_path)


def train_on_and_export(runs: Path, tmp: Path) -> None:
    def nitro(*args: str) -> str:
        done = subprocess.run(
            [sys.executable, "-m", "nitro", *args, "--runs", str(runs)], capture_output=True, text=True
        )
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
        return done.stdout

    folder = RunFolder(runs / ready_bot.NAME)
    state = folder.load_latest()
    assert state is not None
    steps = int(state["agent_steps"])
    nitro("resume", ready_bot.NAME, "--steps", str(steps + 1))
    newest = folder.load_latest()
    assert newest is not None and newest["agent_steps"] > steps
    assert newest["started_from"] == ready_bot.STARTED_FROM, "still so after training on"
    nitro("train", str(folder.settings), "--name", "child", "--from", ready_bot.NAME, "--steps", "1")
    child = RunFolder(runs / "child").load_latest()
    assert child is not None and str(child["started_from"]).startswith(ready_bot.NAME)
    # The dashboard's New bot from this one and Change the network's size, each then started.
    assert Api(ROOT, runs).copy_bot(ready_bot.NAME, "my-bot", True)["made"] == "my-bot"
    nitro("resume", "my-bot", "--steps", "1")
    mine = RunFolder(runs / "my-bot").load_latest()
    assert mine is not None and str(mine["started_from"]).startswith(ready_bot.NAME)
    nitro("surgery", ready_bot.NAME, "--widen", "2", "--as", "wide")
    nitro("resume", "wide", "--steps", str(newest["agent_steps"] + 1))
    wide = RunFolder(runs / "wide").load_latest()
    assert wide is not None and wide["agent_steps"] > newest["agent_steps"]
    out = tmp / "rlbot"
    nitro("export", ready_bot.NAME, "--out", str(out), "--no-build")
    data = (out / "policy.nwt").read_bytes()
    size = int.from_bytes(data[12:16], "little")
    header = json.loads(data[16 : 16 + size])
    assert header["num_actions"] == 90 and header["game"]["team_size"] == 1


# ---------- the page ----------
def test_the_pages_buttons_add_it_and_then_go(
    tmp_path: Path, ours: dict[str, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_api = playwright_or_skip()
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            for place in ("welcome", "empty", "garage"):
                runs = tmp_path / place / "runs"
                runs.mkdir(parents=True)
                api = quiet(Api(ROOT, runs))
                if place != "welcome":
                    api.set_pref("setup_done", True)
                if place == "garage":
                    make_bot(runs, "mine")
                tab = opened(browser, api, errors)
                assert tab.locator("#g-ready").count() == 1, place
                # The viewer itself is tested in test_dashboard_watch.py: here, that it is asked to play live.
                tab.evaluate("window.shown = []; watchShow = (bot, what) => { shown.push([bot, what]); }; 0")
                tab.dblclick("#g-ready")
                tab.wait_for_function("shown.length")
                assert tab.evaluate("shown") == [[ready_bot.NAME, {"live": {"size": 1, "follow": True}}]], (
                    "one press: added, opened and playing"
                )
                assert (runs / ready_bot.NAME / "run.json").is_file()
                assert "real players" in api.bot(ready_bot.NAME)["notes"]["bot"]
                tab.click(".nav [data-go=home]")
                tab.wait_for_selector(f"#bay-{ready_bot.NAME}")
                assert tab.locator("#g-ready").count() == 0, f"{place}: gone once it is there"
                assert tab.evaluate("COMMANDS.find(c => c.id === 'ready-bot').when()") is True
                if place == "welcome":
                    assert tab.text_content("#setup-next") == "Make your own bot", (
                        "it does not count as theirs"
                    )
                tab.close()

            runs = tmp_path / "trained on" / "runs"
            runs.mkdir(parents=True)
            card = json.loads(ready_bot.CARD.read_text(encoding="utf-8"))
            ready_bot.CARD.write_text(json.dumps(card | {"steps": 1000}), encoding="utf-8")
            api = quiet(Api(ROOT, runs))
            api.add_ready_bot()
            saves = RunFolder(runs / ready_bot.NAME).checkpoints
            tab = opened(browser, api, errors)
            tab.click(f"#main [data-bot={ready_bot.NAME}] >> nth=0")
            tab.wait_for_function("S.tools")
            assert tab.locator("[data-act=ready-back]").count() == 0, "as it came"
            started: list[str] = []
            api.start = lambda name: started.append(name) or {"started": True}  # type: ignore[method-assign, func-returns-value]
            tab.evaluate("S.home.ready_bot.steps = 1000; ACTIONS.start()")
            assert "gets worse" in tab.text_content(".modal") and not started, "asked first"
            tab.click("[data-act=ready-train]")
            tab.wait_for_selector(".toast >> text=Starting")
            assert started == [ready_bot.NAME]
            shutil.copytree(saves / f"{1000:012d}", saves / f"{2000:012d}")
            tab.evaluate("refreshBot()")
            tab.click("[data-act=ready-back] >> nth=0")
            tab.wait_for_selector(".modal h2 >> text=Go back to")
            assert "1.0K steps" in tab.text_content(".modal h2")
            tab.close()

            runs = tmp_path / "taken" / "runs"
            runs.mkdir(parents=True)
            make_bot(runs, ready_bot.NAME)
            tab = opened(browser, quiet(Api(ROOT, runs)), errors)
            tab.evaluate("COMMANDS.find(c => c.id === 'ready-bot').run()")
            tab.wait_for_selector("#up-name")
            assert "already a bot called" in tab.text_content(".modal h2")
            tab.click("[data-act=unpack-rename]")
            tab.wait_for_selector("[role=tab]")
            assert (runs / f"{ready_bot.NAME}-2" / "run.json").is_file()
            tab.close()

            monkeypatch.setattr(ready_bot, "FILE", tmp_path / "gone.zip")
            for bots in (0, 1):
                runs = tmp_path / f"without-{bots}" / "runs"
                runs.mkdir(parents=True)
                if bots:
                    make_bot(runs, "mine")
                tab = opened(browser, quiet(Api(ROOT, runs)), errors)
                assert tab.locator("#g-ready").count() == 0, "no file, no button"
                assert "ready-trained" not in tab.text_content("#main")
                refresh(tab)
                assert tab.evaluate("COMMANDS.find(c => c.id === 'ready-bot').when()") is False
                tab.close()
        finally:
            browser.close()
    assert errors == []


# ---------- the file that ships ----------
@NEEDS_THE_BOT
def test_the_bot_that_ships_is_whole_and_opens_without_a_word(tmp_path: Path) -> None:
    ready_bot.check()
    card = json.loads(ready_bot.CARD.read_text(encoding="utf-8"))
    assert card["steps"] >= 100_000_000, "a toy bot, made to try the pack"
    api = Api(ROOT, tmp_path / "runs")
    assert api.add_ready_bot() == {"unpacked": ready_bot.NAME, "notes": [], "rust": []}
    folder = RunFolder(tmp_path / "runs" / ready_bot.NAME)
    assert [int(save.name) for save in folder.complete_checkpoints()] == [card["steps"]]
    config, starter = folder.load_settings(folder.load_latest()), load_config(STARTER)
    # What a starter bot must share with it to start from it and play as it does. run.precision may change.
    ours, theirs = fixed_settings(config), fixed_settings(starter)
    assert "env.action_masks" in ours and "env.ball_prediction" in ours
    assert {k: v for k, v in ours.items() if k != "run.precision"} == {
        k: v for k, v in theirs.items() if k != "run.precision"
    }
    for name in ("tick_skip", "action_delay"):
        assert getattr(config.env, name) == getattr(starter.env, name), name


@NEEDS_THE_BOT
@NEEDS_MESHES
def test_the_bot_that_ships_trains_on_and_becomes_an_rlbot_bot(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    Api(ROOT, runs).add_ready_bot()
    settings = RunFolder(runs / ready_bot.NAME).settings
    settings.write_text(small(settings.read_text(encoding="utf-8"), networks=False), encoding="utf-8")
    train_on_and_export(runs, tmp_path)


def test_the_handbook_tells_of_it_once_it_is_there_and_not_before() -> None:
    page = (ROOT / "docs" / "guide" / "first-bot.md").read_text(encoding="utf-8")
    told = "A bot that is already trained" in page
    assert told == ready_bot.FILE.is_file(), "the bot's file and the pages about it go in together"


def test_every_zip_in_the_folder_is_the_one_that_is_checked() -> None:
    """The release check opens the zips there: none may come in another way."""
    listed = subprocess.run(
        ["git", "ls-files", "configs/ready-bots"], cwd=ROOT, capture_output=True, text=True
    )
    zips = [name for name in listed.stdout.split() if zipfile.is_zipfile(ROOT / name)]
    assert zips in ([], [ready_bot.FILE.relative_to(ROOT).as_posix()])
