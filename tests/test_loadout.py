"""The car design of an RLBot bot (`nitro.loadout`): reading, checking and writing loadout.toml, the item
names and presets the dashboard's editor offers, `nitro export --loadout` and the editor's export command."""

from __future__ import annotations

import copy
import tomllib
from pathlib import Path
from typing import Any

import pytest

from browser import open_bot, open_chromium, playwright_or_skip
from nitro import cli, loadout
from nitro.dashboard.api import Api
from nitro.export import export_run
from test_dashboard_bot import make_bot, opened
from test_export import _saved_run

# What `nitro export` wrote before the editor existed: new bot folders still get exactly this look.
OLD_BLUE = {
    "team_color_id": 27,
    "custom_color_id": 75,
    "car_id": 23,
    "wheels_id": 1565,
    "boost_id": 35,
    "paint_finish_id": 1681,
    "custom_finish_id": 1681,
    "trails_id": 3220,
    "goal_explosion_id": 3018,
}


def test_the_default_look_is_the_one_export_always_wrote_and_names_its_items() -> None:
    text = loadout.to_toml(loadout.DEFAULT)
    data = tomllib.loads(text)
    assert {k: v for k, v in data["blue_loadout"].items() if v and k != "paint"} == OLD_BLUE
    assert data["orange_loadout"]["team_color_id"] == 9
    assert data["blue_loadout"]["paint"]["car_paint_id"] == 12
    assert data["orange_loadout"]["paint"]["wheels_paint_id"] == 14
    assert "car_id = 23  # Octane" in text and "car_paint_id = 12  # Titanium White" in text
    assert "wheels_id = 1565  # Spiralis" in text


def test_every_preset_is_a_valid_design_with_known_items(tmp_path: Path) -> None:
    assert next(iter(loadout.PRESETS.values())) == loadout.DEFAULT, "NitroLearn's own look comes first"
    for name, design in loadout.PRESETS.items():
        assert loadout.checked(design) == design and loadout.notes(design) == [], name
        file = tmp_path / "loadout.toml"
        file.write_text(loadout.to_toml(design), encoding="utf-8")
        assert loadout.read(file) == design, name
    assert loadout.item_name("Body", loadout.PRESETS["Fennec"]["blue"]["car_id"]) == "Fennec"


def test_a_design_is_checked_value_by_value() -> None:
    design = copy.deepcopy(loadout.DEFAULT)
    del design["orange"]
    filled = loadout.checked(design)
    assert filled["orange"] == loadout.DEFAULT["orange"], "a team left out keeps NitroLearn's look"
    sparse = loadout.checked({"blue": {"car_id": 403}})
    assert sparse["blue"]["car_id"] == 403 and sparse["blue"]["wheels_id"] == 0, "left out = none, as RLBot"
    assert sparse["blue"]["paint"]["car_paint_id"] == 0
    assert loadout.checked({"blue": {"car_id": 403.0}})["blue"]["car_id"] == 403

    def problem(value: object) -> str:
        with pytest.raises(loadout.LoadoutError) as info:
            loadout.checked(value)
        return str(info.value)

    assert "blue.team_color_id must be 0 to 69, not 70" in problem({"blue": {"team_color_id": 70}})
    assert "custom_color_id must be 0 to 104" in problem({"orange": {"custom_color_id": 105}})
    assert "blue.wheels_id must be 0 or more" in problem({"blue": {"wheels_id": -1}})
    assert "whole number" in problem({"blue": {"car_id": "Octane"}})
    assert "whole number" in problem({"blue": {"car_id": 2.5}})
    assert "whole number" in problem({"blue": {"car_id": True}})
    assert "whole number" in problem({"blue": {"car_id": float("nan")}})
    assert "whole number" in problem({"blue": {"car_id": "inf"}})
    assert "blue.paint.car_paint_id must be 0 to 18" in problem({"blue": {"paint": {"car_paint_id": 19}}})
    assert "unknown setting 'colour'" in problem({"blue": {"colour": 1}})
    assert "only blue and orange" in problem({"green": {}})
    assert "a table for each team" in problem([1, 2])


def test_notes_name_unknown_items_and_a_decal_for_another_body() -> None:
    design = copy.deepcopy(loadout.DEFAULT)
    design["blue"]["wheels_id"] = 999_999
    fennec = next(i for i, n in loadout.items("Skin").items() if n.startswith("Fennec: "))
    design["orange"]["decal_id"] = fennec  # on an Octane
    found = loadout.notes(design)
    assert found[0] == "blue: wheels 999999 is not a known wheels item"
    assert found[1].startswith("orange: the decal 'Fennec: ")
    assert found[1].endswith("made for another car body than Octane")
    assert loadout.item_name("Wheels", 999_999) == "item 999999" and loadout.item_name("Wheels", 0) == "None"


def test_reading_a_loadout_file_says_what_is_wrong(tmp_path: Path) -> None:
    file = tmp_path / "loadout.toml"

    def problem(text: str) -> str:
        file.write_text(text, encoding="utf-8")
        with pytest.raises(loadout.LoadoutError) as info:
            loadout.read(file)
        return str(info.value)

    assert "not a valid TOML file" in problem("[blue_loadout\n")
    assert "not [cars]" in problem("[cars]\n")
    assert "no [blue_loadout] or [orange_loadout]" in problem("")
    assert "blue.car_id must be 0 or more" in problem("[blue_loadout]\ncar_id = -3\n")
    with pytest.raises(loadout.LoadoutError, match="cannot read"):
        loadout.read(tmp_path / "none.toml")


def test_the_editor_s_choices_list_every_slot_by_name() -> None:
    offered = loadout.choices()
    keys = [slot["key"] for slot in offered["slots"]]
    assert keys == [slot.key for slot in loadout.SLOTS]
    body = offered["slots"][0]
    assert body["items"][0] == [0, "None"] and [23, "Octane"] in body["items"]
    assert body["paint"] == "car_paint_id"
    names = [name for _, name in body["items"][1:]]
    assert names == sorted(names, key=str.lower), "by name"
    assert len(offered["paints"]) == loadout.MAX_PAINT + 1 and offered["paints"][12] == [12, "Titanium White"]
    assert {len(v) for v in offered["colours"].values()} == {70, 105}
    assert offered["presets"][0]["name"] == "NitroLearn (Octane)"


def test_export_writes_a_chosen_design_and_otherwise_keeps_the_folder_s_own(tmp_path: Path) -> None:
    folder = _saved_run(tmp_path)
    out = tmp_path / "bots" / "my-bot"
    export_run(folder, out, None, build=False)
    assert loadout.read(out / loadout.FILE) == loadout.DEFAULT, "a new folder gets NitroLearn's look"
    export_run(folder, out, None, build=False, car=loadout.PRESETS["Dominus"])
    assert loadout.read(out / loadout.FILE)["blue"]["car_id"] == 403, "a chosen design replaces it"
    (out / loadout.FILE).write_text("# mine\n", encoding="utf-8")
    export_run(folder, out, None, build=False)
    assert (out / loadout.FILE).read_text(encoding="utf-8") == "# mine\n", "no design given: kept"
    with pytest.raises(loadout.LoadoutError):
        export_run(folder, out, None, build=False, car={"blue": {"car_id": -1}})


def test_nitro_export_takes_a_loadout_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _saved_run(tmp_path)
    mine = tmp_path / "mine.toml"
    design = copy.deepcopy(loadout.PRESETS["Merc"])
    design["blue"]["wheels_id"] = 999_999
    mine.write_text(loadout.to_toml(design), encoding="utf-8")
    out = tmp_path / "bots" / "my-bot"
    args = ["export", "my-bot", "--runs", str(tmp_path / "runs"), "--out", str(out), "--no-build"]
    assert cli.main([*args, "--loadout", str(mine)]) == 0
    assert loadout.read(out / loadout.FILE) == design
    assert "Note: blue: wheels 999999 is not a known wheels item" in capsys.readouterr().out
    mine.write_text("[blue_loadout]\nteam_color_id = 99\n", encoding="utf-8")
    assert cli.main([*args, "--loadout", str(mine)]) == 1
    assert "The car design cannot be used:" in capsys.readouterr().err
    assert loadout.read(out / loadout.FILE) == design, "a refused design changes nothing"


def test_the_dashboard_s_editor_starts_from_the_bot_s_design_and_exports_a_new_one(tmp_path: Path) -> None:
    project, runs = tmp_path / "project", tmp_path / "runs"
    project.mkdir()
    make_bot(runs, "racer", saves=1)
    api = Api(project, runs)
    offered = api.loadout_choices("racer")
    assert offered["source"] == "default" and offered["design"] == loadout.DEFAULT and offered["notes"] == []
    assert [slot["key"] for slot in offered["slots"]][:2] == ["car_id", "decal_id"]

    made = project / "bots" / "racer"
    made.mkdir(parents=True)
    (made / loadout.FILE).write_text(loadout.to_toml(loadout.PRESETS["Fennec"]), encoding="utf-8")
    assert api.loadout_choices("racer")["source"] == "bot folder"

    untouched = api.tool_command("racer", "export", {})
    assert "--loadout" not in untouched["command"], "untouched: the bot folder's file is kept"
    chosen = api.tool_command("racer", "export", {"car": loadout.PRESETS["Breakout"]})
    saved = runs / "racer" / loadout.FILE
    assert chosen["command"].endswith(f"--loadout {saved}")
    assert not saved.exists(), "asking for the command writes nothing"
    bad = api.tool_command("racer", "export", {"car": {"blue": {"team_color_id": 99}}})
    assert bad["error"].startswith("the car design: blue.team_color_id must be 0 to 69")

    api.tool_start("racer", "export", {"car": loadout.PRESETS["Breakout"]})
    assert loadout.read(saved) == loadout.PRESETS["Breakout"], "kept in the bot's folder for the export"
    again = api.loadout_choices("racer")
    assert again["source"] == "chosen" and again["design"] == loadout.PRESETS["Breakout"]


def test_the_car_design_editor_in_the_page(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    project, runs = tmp_path / "project", tmp_path / "runs"
    make_bot(runs, "racer", saves=1)
    api = Api(project, runs)
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors, viewport={"width": 900, "height": 900})
            open_bot(tab, "racer")
            tab.click("[data-tab=tools]")
            tab.click("#tools-page [data-tool=export]")
            tab.wait_for_selector("[data-car-item=car_id]")
            assert tab.input_value("[data-car-item=car_id]") == "Octane"
            assert tab.input_value("[data-car-item=wheels_id]") == "Spiralis"
            tab.wait_for_selector("#tool-command")
            assert "--loadout" not in tab.text_content("#tool-command"), "untouched: nothing to write"

            def design() -> Any:
                return tab.evaluate("S.tool.options.car")

            tab.fill("[data-car-item=car_id]", "fennec")
            tab.dispatch_event("[data-car-item=car_id]", "change")
            tab.wait_for_selector("#tool-command >> text=--loadout")
            assert (
                design()["blue"]["car_id"] == 4284 and tab.input_value("[data-car-item=car_id]") == "Fennec"
            )
            decals = tab.eval_on_selector_all("#car-dl-decal_id option", "els => els.map(e => e.value)")
            assert decals and all(": " not in d or d.startswith("Fennec: ") for d in decals), "its own decals"

            tab.fill("[data-car-item=wheels_id]", "no such wheels")
            tab.dispatch_event("[data-car-item=wheels_id]", "change")
            assert 'no wheels called "no such wheels"' in tab.text_content(".banner.warn")
            assert design()["blue"]["wheels_id"] == 1565, "a name not in the list changes nothing"

            tab.select_option("[data-car-paint=car_paint_id]", "1")
            tab.click("[data-car-colour=custom_color_id][data-v='90']")
            assert (
                design()["blue"]["paint"]["car_paint_id"] == 1 and design()["blue"]["custom_color_id"] == 90
            )
            tab.click("[data-seg=car-team] [data-v=orange]")
            assert tab.input_value("[data-car-item=car_id]") == "Octane", (
                "the orange car is still the default"
            )
            tab.click("[data-seg=car-team] [data-v=blue]")
            tab.click("[data-act=car-copy]")
            orange = design()["orange"]
            assert orange["car_id"] == 4284 and orange["team_color_id"] == 9, (
                "copied, its own main colour kept"
            )

            tab.select_option("[data-car-preset]", "1")  # Dominus
            assert design() == loadout.PRESETS["Dominus"]
            assert tab.input_value("[data-car-item=car_id]") == "Dominus"
            assert tab.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            tab.screenshot(path=str(tmp_path / "editor.png"), full_page=True)
        finally:
            browser.close()
    assert errors == []
