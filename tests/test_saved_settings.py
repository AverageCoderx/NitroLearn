"""A save's settings written back into the run's settings.toml: the same settings to the last
value, comments kept, and what another version of NitroLearn had or lacked named instead of refused."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from nitro import saved_settings
from nitro.config.loader import ConfigError
from nitro.runs import RunFolder, all_settings, fixed_settings, setting_changes

ROOT = Path(__file__).parents[1]
TEXT = """# my own notes
[run]
device = "cpu"
seed = 3   # lucky

[model]
policy = [16]
value = [16]

[ppo]
entropy = 0.02  # explores

[[rewards]]
name = "goal"
weight = 40.0
"""
THEN = TEXT.replace("0.02", "0.01").replace("40.0", "10.0")


def a_run(root: Path, text: str = TEXT, base: Path | None = None) -> RunFolder:
    root.mkdir(parents=True, exist_ok=True)
    folder = RunFolder(root)
    folder.settings.write_text(text, encoding="utf-8")
    folder.info.write_text(json.dumps({"settings_dir": str(base or root)}), encoding="utf-8")
    return folder


def recorded(folder: RunFolder, text: str) -> dict[str, Any]:
    """What a save made with `text` holds as its settings."""
    return all_settings(folder.load_settings(text=text), folder.root)


def a_save(folder: RunFolder, text: str, **changed: Any) -> dict[str, Any]:
    config = folder.load_settings(text=text)
    return {
        "agent_steps": 1,
        "settings": fixed_settings(config),
        "all_settings": recorded(folder, text) | changed,
    }


def back(folder: RunFolder, saved: dict[str, Any]) -> saved_settings.Restored:
    """`restore`, checked by reading the file it gives."""
    found = saved_settings.restore(folder, saved)
    now = {k: v for k, v in recorded(folder, found.text).items() if k in saved}
    assert setting_changes(saved, now) == [] or found.gone
    return found


# ---------- the same settings ----------
def test_any_shipped_settings_file_turns_into_any_other_ones_settings(tmp_path: Path) -> None:
    base = ROOT / "configs" / "x"
    texts = {}
    for file in sorted((ROOT / "configs").rglob("*.toml")):
        folder = a_run(tmp_path / "a", file.read_text(encoding="utf-8-sig"), base)
        try:
            folder.load_settings()
        except (ConfigError, OSError):
            continue
        texts[file.name] = folder.settings.read_text(encoding="utf-8")
    pairs = [(a, b) for a in texts for b in texts if a != b]
    assert len(texts) > 10
    for a, b in random.Random(5).sample(pairs, 60):
        saved = recorded(folder, texts[b])
        found = saved_settings.restore(a_run(tmp_path / "a", texts[a], base), saved)
        assert not (found.newer or found.gone), (a, b)
        now = recorded(folder, found.text)
        assert setting_changes(saved, now, moved=True) == [], (a, b)


def test_only_what_changed_is_written_so_the_files_comments_stay(tmp_path: Path) -> None:
    folder = a_run(tmp_path / "a")
    found = back(folder, recorded(folder, THEN))
    assert "# my own notes" in found.text and "seed = 3   # lucky" in found.text
    assert "entropy = 0.01  # explores" in found.text and "weight = 10.0" in found.text
    assert back(folder, recorded(folder, TEXT)).text == TEXT, "nothing changed: the file as it is"


OWN = '\n[[rewards]]\nname = "example_ball_height"\nweight = 3\npower = 2.0\n'
GROUP = (
    '\n[[rewards]]\nname = "all_of"\nparts = [{ name = "example_ball_height", power = 2.0 }, '
    '{ name = "alignment" }]\n'
)
BUILT = (
    '\n[[rewards]]\nname = "built"\ntitle = "touch_up_high"\nweight = 20\n'
    '[[rewards.terms]]\nwhen = ["in_air", "touching_ball", { ball_above = 300 }]\nmeasure = "one"\n'
)
STARTS = '\n[[state_setters]]\nname = "random"\nweight = 2.0\n\n[[state_setters]]\nname = "kickoff"\n'


@pytest.mark.parametrize("part", [OWN, GROUP, BUILT, STARTS])
def test_rewards_of_ones_own_groups_ramps_and_starts_come_and_go(tmp_path: Path, part: str) -> None:
    folder = a_run(tmp_path / "a")
    for today, then in ((TEXT, TEXT + part), (TEXT + part, TEXT), (THEN + part, TEXT + part)):
        folder.settings.write_text(today, encoding="utf-8")
        saved = recorded(folder, then)
        found = back(folder, saved)
        assert not (found.newer or found.gone or found.missing)
        assert recorded(folder, found.text) == saved


# ---------- another version of NitroLearn ----------
def test_settings_newer_than_the_save_go_back_to_their_default_and_are_named(tmp_path: Path) -> None:
    """Review finding 5: one such setting used to switch the whole choice off."""
    folder = a_run(tmp_path / "a", TEXT.replace("seed = 3   # lucky", "seed = 3\nsaves_disk_gb = 50.0"))
    saved = recorded(folder, THEN)
    for key in ("run.saves_disk_gb", "run.metrics_max_mb"):
        del saved[key]
    found = back(folder, saved)
    assert found.newer == [saved_settings._name("run.saves_disk_gb")], "the other one is not in the file"
    assert "saves_disk_gb" not in found.text and "entropy = 0.01" in found.text
    chosen = saved_settings.choices(folder, a_save(folder, THEN) | {"all_settings": saved})
    assert chosen.saved == "" and saved_settings.as_json(chosen)["newer"] == found.newer


def test_settings_this_version_no_longer_has_are_left_out_and_named(tmp_path: Path) -> None:
    folder = a_run(tmp_path / "a")
    saved = recorded(folder, THEN + OWN)
    saved["ppo.gone_setting"] = True
    saved["rewards"][0]["old_way"] = 7
    saved["rewards"][1]["settings"].append(["old_power", 1.0])
    found = saved_settings.restore(folder, saved)
    assert len(found.gone) == 3 and "Goal: Old way" in found.gone, found.gone
    assert "gone_setting" not in found.text and "old_" not in found.text
    assert recorded(folder, found.text)["ppo.entropy"] == 0.01
    state = a_save(folder, THEN + OWN) | {"all_settings": saved}
    assert saved_settings.choices(folder, state).saved == ""


# ---------- when a choice is not possible ----------
def test_each_choice_that_cannot_be_used_says_why(tmp_path: Path) -> None:
    folder = a_run(tmp_path / "a")
    state = a_save(folder, THEN)
    both = saved_settings.choices(folder, state)
    assert both.today == both.saved == "" and both.differences == [
        "Goal 10 -> 40",
        "Exploration bonus (entropy) 0.01 -> 0.02",
    ]

    folder.settings.write_text(TEXT.replace("policy = [16]", "policy = [32]"), encoding="utf-8")
    wider = saved_settings.choices(folder, state)
    assert wider.today.startswith("Its networks do not fit them: was [16] when the run was saved")
    assert wider.saved == "" and wider.restored is not None and "policy = [16]" in wider.restored.text

    old = saved_settings.choices(
        a_run(tmp_path / "a"), {k: v for k, v in state.items() if k != "all_settings"}
    )
    assert (
        old.today == "" and old.differences == [] and "before NitroLearn kept a save's settings" in old.saved
    )

    gone = a_save(folder, THEN + OWN)
    gone["all_settings"]["rewards"][1]["name"] = "my_deleted_reward"
    lost = saved_settings.choices(a_run(tmp_path / "a"), gone)
    assert lost.today == "" and lost.restored is None
    assert "cannot read them" in lost.saved and "my_deleted_reward" in lost.saved


def test_speed_settings_among_the_differences_are_told_apart(tmp_path: Path) -> None:
    folder = a_run(tmp_path / "a", TEXT.replace("[ppo]", "[env]\nthreads = 3\n\n[ppo]"))
    found = saved_settings.choices(folder, a_save(folder, THEN))
    assert found.speed == ["Processor threads for the games 0 -> 3"]
    assert found.differences[-1:] == found.speed and len(found.differences) == 3


def test_files_a_save_names_are_found_where_they_are_on_this_computer(tmp_path: Path) -> None:
    """A bot moved from another computer: the file has the same name in another folder."""
    here = tmp_path / "a" / "data" / "moments.csv"
    start = '\n[[state_setters]]\nname = "snapshots"\nfile = "data/moments.csv"\nweight = {}\n'
    folder = a_run(tmp_path / "a", TEXT + start.format("2.0"))
    here.parent.mkdir()
    here.write_text("x", encoding="utf-8")
    saved = recorded(folder, TEXT + start.format("1.0"))
    assert saved["state_setters"][0]["file"] == "data/moments.csv", "as a save names it"
    assert 'file = "data/moments.csv"' in back(folder, saved).text
    saved["state_setters"][0]["file"] = "D:\\bots\\data\\moments.csv"
    found = saved_settings.restore(folder, saved)
    assert 'file = "data/moments.csv"' in found.text and found.missing == [], "as a settings file writes it"
    state = a_save(folder, TEXT) | {"all_settings": saved}
    saved["state_setters"][0]["file"] = "D:\\bots\\data\\other.csv"
    assert "no such file" in saved_settings.choices(folder, state).saved

    folder = a_run(tmp_path / "b")
    saved = recorded(folder, TEXT + f'\n[replay_mix]\nreplays = ["{(tmp_path / "gone").as_posix()}"]\n')
    found = saved_settings.restore(folder, saved)
    assert found.missing == [str(tmp_path / "gone")], "only named: training says so too when it starts"
