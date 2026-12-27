"""What can my PC do? on Check this PC: the arithmetic, the one change it names, the test with throwaway bots
and what the page and + New bot make of its answer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from browser import open_chromium, playwright_or_skip
from nitro import pc_power, pc_state, update
from nitro.dashboard.api import Api
from nitro.pc_power import Row
from test_dashboard import make_bot
from test_dashboard_look import opened

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "python" / "nitro" / "dashboard" / "web"


def rows(small: float | None, medium: float | None = None, large: float | None = None) -> list[Row]:
    speeds = [small, medium, large, None]
    sizes = (400, 1300, 8000, 13000)
    return [Row(b.key, b.title, n, s) for b, n, s in zip(pc_power.BRAINS, sizes, speeds, strict=True)]


# ---------- the arithmetic ----------


def test_a_size_there_was_no_time_for_is_worked_out_from_the_two_before_it() -> None:
    timed = rows(1000.0, 500.0)
    pc_power.calculated(timed)
    large = timed[2]
    # 1 ms and 2 ms a step at 400 and 1,300 parameters: 1/900 ms more for each one more.
    assert large.how == "calculated"
    assert large.steps_per_second == pytest.approx(1000 / (2 + (8000 - 1300) / 900))
    one = rows(1000.0)
    pc_power.calculated(one)
    assert one[1].how == "guess", "from one size only"
    assert one[1].steps_per_second is not None and one[1].steps_per_second < 1000


def test_the_size_that_suits_a_pc() -> None:
    assert pc_power.suits(rows(24_000.0, 11_000.0, 2_600.0)) == ("small", "")  # a processor
    assert pc_power.suits(rows(120_000.0, 45_000.0, 9_000.0)) == ("medium", "")  # an old card
    assert pc_power.suits(rows(400_000.0, 205_000.0, 78_000.0)) == ("medium", "large")
    full = rows(400_000.0, 205_000.0, 78_000.0)
    full[2].fits = False
    assert pc_power.suits(full) == ("medium", ""), "a brain that does not fit is never advised"


@pytest.mark.parametrize(
    ("facts", "title"),
    [
        ({"on_card": False, "card_unused": True, "card": "RTX 3060"}, "Let NitroLearn use the graphics card"),
        ({"on_card": True, "on_battery": True, "others": 0.9}, "Plug in the charger"),
        ({"on_card": True, "battery_saver": True}, "Switch the battery saver off"),
        ({"on_card": True, "others": 0.4}, "Close other programs while it trains"),
        ({"on_card": True, "others": 0.1, "card_busy": 0.8}, "Close what uses the graphics card"),
        ({"on_card": True, "card_taken": 0.6}, "Free the graphics card's memory"),
        ({"on_card": True}, "More hours"),
        ({"on_card": False}, "Pick the Small brain"),
    ],
)
def test_the_one_change_that_helps_most(facts: dict[str, Any], title: str) -> None:
    best = "medium" if facts["on_card"] else "small"
    found = pc_power.change(facts, rows(24_000.0, 11_000.0), best)
    assert found["title"] == title and found["how"] in ("measured", "calculated", "guess")


# ---------- the test itself, without training ----------


class Bots:
    def __init__(self, project: Path, folder: Path) -> None:
        pass

    def make(self, brain: Any) -> Any:
        return brain.key


def without_training(monkeypatch: pytest.MonkeyPatch, timed: Any, card: bool = False) -> None:
    import torch

    monkeypatch.setattr(pc_power, "_Bots", Bots)
    monkeypatch.setattr(pc_power, "_timed", timed)
    monkeypatch.setattr(pc_state, "processor_busy", lambda: 0.02)
    monkeypatch.setattr(pc_state, "power", lambda: pc_state.Power(False, False))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: card)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "NVIDIA GeForce RTX 3060")


def test_the_sizes_there_is_no_time_for_are_calculated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    speeds = {"small": 26_000.0, "medium": 9_000.0}
    without_training(monkeypatch, lambda made, left: (speeds[made], None))
    monkeypatch.setattr(pc_state, "cards", lambda: [])
    monkeypatch.setattr(pc_power, "_time_for", lambda rows, at, left: at < 2)
    found = pc_power.measure(tmp_path, tmp_path, lambda what, share: None)
    assert [r["how"] for r in found["rows"]] == ["measured", "measured", "calculated", "calculated"]
    assert found["best"] == "small" and found["change"]["title"] == "Pick the Small brain"
    assert not found["facts"]["card_unused"]
    monkeypatch.setattr(pc_state, "cards", lambda: [pc_state.Card("NVIDIA GeForce RTX 3060")])
    found = pc_power.measure(tmp_path, tmp_path, lambda what, share: None)
    assert found["change"]["title"] == "Let NitroLearn use the graphics card"


def test_a_card_that_runs_full_ends_the_sizes_and_not_the_test(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def timed(made: Any, left: float) -> tuple[float, float]:
        if made == "large":
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return {"small": 300_000.0, "medium": 150_000.0}[made], 0.2

    without_training(monkeypatch, timed, card=True)
    monkeypatch.setattr(pc_state, "cards", lambda: [])
    found = pc_power.measure(tmp_path, tmp_path, lambda what, share: None)
    assert [r["fits"] for r in found["rows"]] == [True, True, False, False]
    assert found["best"] == "medium"

    def broken(made: Any, left: float) -> tuple[float, float]:
        raise RuntimeError("something else")

    monkeypatch.setattr(pc_power, "_timed", broken)
    with pytest.raises(RuntimeError, match="something else"):
        pc_power.measure(tmp_path, tmp_path, lambda what, share: None)


def test_a_slow_pc_is_not_kept_waiting() -> None:
    slow = rows(3_000.0)  # a round of the Medium brain would take a minute
    assert not pc_power._time_for(slow, 1, 30.0)
    assert pc_power._time_for(rows(300_000.0), 1, 30.0)


def test_the_answer_is_kept_and_nothing_else(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runs = tmp_path / "Meine Böts"
    make_bot(runs, "mine")
    answer = {"version": pc_power.VERSION, "at": 5.0, "facts": {"on_battery": True}}
    first = answer | {"rows": [{"key": "small", "steps_per_second": 7.0}]}

    def measured(project: Path, folder: Path, say: Any) -> dict[str, Any]:
        (folder / "small-1").mkdir()
        say("Training a bot with the Small brain", 0.4)
        assert pc_power.progress(runs) == {"doing": "Training a bot with the Small brain", "share": 0.4}
        return dict(first)

    monkeypatch.setattr(pc_power, "measure", measured)
    assert pc_power.test(ROOT, runs) == 0 == pc_power.test(ROOT, runs)
    found = pc_power.result(runs)
    assert found is not None and found["before"]["speeds"] == {"small": 7.0}, "the last one beside the new"
    left = sorted(p.name for p in pc_power.folder_of(runs).iterdir())
    assert left == [pc_power.RESULT], "no throwaway bot stays"
    (pc_power.folder_of(runs) / pc_power.RESULT).write_text("{ cut off", encoding="utf-8")
    assert pc_power.result(runs) is None


def test_it_trains_a_real_bot_of_the_starters_kind(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(pc_power, "SECONDS", 1.0)  # the Small brain, one round
    assert pc_power.test(ROOT, tmp_path) == 0
    found = pc_power.result(tmp_path)
    assert found is not None and found["rows"][0]["steps_per_second"] > 100
    assert found["rows"][0]["how"] == "measured" and found["rows"][1]["how"] == "guess"


# ---------- the page and + New bot ----------


def test_the_brains_are_those_of_the_new_bot_page() -> None:
    page = (WEB / "40_wizard.js").read_text(encoding="utf-8")
    listed = re.findall(r'\{ key: "(\w+)", title: "([^"]+)", layers: \[([\d, ]+)\]', page)
    assert [(k, t, tuple(map(int, n.split(",")))) for k, t, n in listed] == [
        (b.key, b.title, b.layers) for b in pc_power.BRAINS
    ]


def test_it_is_not_started_beside_a_training_bot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    api = Api(ROOT, tmp_path / "runs")
    started: list[Any] = []
    monkeypatch.setattr(api._jobs, "start", lambda *args: started.append(args))
    monkeypatch.setattr(update, "trainers", lambda runs: ["Flicker"])
    assert "Flicker is training now" in api.pc_test_start()["error"] and started == []
    monkeypatch.setattr(update, "trainers", lambda runs: [])
    assert api.pc_test_start() == {"started": True}
    assert started[0][2][0] == "pc-test"
    assert api.pc_test_state() == {"state": "none", "result": None}


def test_the_page_shows_the_answer_and_how_each_number_is_known(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    make_bot(runs, "shown")
    api = Api(ROOT, runs)
    api.check_pc = lambda: {"verdict": "", "checks": [], "problems": 0, "warnings": 0}  # type: ignore[method-assign]
    timed = rows(24_500.0, 11_600.0)
    pc_power.calculated(timed)
    facts = {"on_card": False, "threads": 4, "card": "", "laptop": True}
    answer = {
        "version": pc_power.VERSION,
        "at": 1.8e9,
        "facts": facts,
        "rows": [vars(r) for r in timed],
        "best": "small",
        "bigger": "",
        "finds_ball": [1, 3],
        "change": pc_power.change(facts, timed, "small"),
    }
    states: list[dict[str, Any]] = [
        {"state": "none", "result": None},
        {"state": "running", "doing": "Training a bot with the Small brain", "share": 0.5, "result": None},
        {"state": "none", "result": answer},
    ]
    api.pc_test_state = lambda: states[0] if len(states) == 1 else states.pop(0)  # type: ignore[method-assign]
    api.pc_test_start = lambda: {"started": True}  # type: ignore[method-assign]
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            tab.click("#band .nav [data-go=doctor]")
            tab.click("#pc-go")
            tab.wait_for_selector("#pc-test >> text=Training a bot with the Small brain")
            tab.wait_for_selector(".pc-lead >> text=About 2.1 billion steps a day")
            assert tab.locator(".pc-change b").text_content() == "Pick the Small brain"
            found = tab.locator(".pc-table tbody tr").all_text_contents()
            assert "Suits this PC" in found[0] and "Measured" in found[0] and "Calculated" in found[2]
            assert "A laptop gets hot" in tab.text_content(".pc-notes")
        finally:
            browser.close()
    assert errors == []


def answered(runs: Path, best: str, timed: list[Row], **facts: Any) -> None:
    folder = pc_power.folder_of(runs)
    folder.mkdir(parents=True, exist_ok=True)
    answer = {"version": pc_power.VERSION, "at": 1.8e9, "facts": facts, "best": best, "bigger": ""}
    answer |= {"rows": [vars(r) for r in timed], "change": {}, "workers": {}}
    (folder / pc_power.RESULT).write_text(json.dumps(answer), encoding="utf-8")


@pytest.mark.parametrize(("card", "best"), [(True, "small"), (False, "medium")])
def test_a_new_bot_gets_the_brain_the_test_found_right(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, card: bool, best: str
) -> None:
    """A weak card gets Small and a strong processor Medium, whatever is usual without a test."""
    sync_api = playwright_or_skip()
    monkeypatch.setattr("nitro.dashboard.machine.graphics_card", lambda: card)
    runs = tmp_path / "runs"
    make_bot(runs, "shown")
    timed = rows(50_000.0, 40_000.0)
    pc_power.calculated(timed)
    answered(runs, best, timed, on_card=card)
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, Api(ROOT, runs), errors)
            tab.evaluate("newBotWizard()")
            tab.wait_for_function("pcBrain()")
            tab.click("#wz-next")
            tab.fill("#wz-name", "new-one")
            tab.click("#wz-next")
            tab.wait_for_selector(".wiz-brains")
            assert tab.get_attribute(f"#wz-brain-{best}", "aria-pressed") == "true"
            assert "On this PC about 4.3 billion steps a day (measured)" in tab.text_content(
                "#wz-brain-small"
            )
            tab.evaluate("newBotWizard(true)")
            assert "Your test of this PC found it the right size here" in tab.text_content("#main")
        finally:
            browser.close()
    assert errors == []


def test_a_brain_made_for_a_bigger_card_says_so(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    monkeypatch.setattr("nitro.dashboard.machine.graphics_card", lambda: True)
    monkeypatch.setattr("nitro.dashboard.machine.card_gb", lambda: 7.8)  # an 8 GB card as its driver says it
    runs = tmp_path / "runs"
    make_bot(runs, "shown")
    timed = rows(200_000.0, 90_000.0)
    timed[3].fits = False
    answered(runs, "medium", timed, on_card=True)
    errors: list[str] = []

    def brains(tab: Any, kind: str) -> dict[str, str]:
        tab.evaluate("newBotWizard()")
        tab.wait_for_function("pcBrain()")
        tab.click(f"[data-kind='preset:{kind}']")
        for step in ("#wz-name", ".wiz-brains"):
            tab.click("#wz-next")
            tab.wait_for_selector(step)
            if step == "#wz-name":
                tab.fill(step, "new-one")
        found = tab.locator("[data-brain]")
        return {
            found.nth(i).get_attribute("data-brain"): found.nth(i).text_content()
            for i in range(found.count())
        }

    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, Api(ROOT, runs), errors)
            gco = brains(tab, "gco_1v1_starter")
            assert "May not fit: this card has 8 GB" in gco["full"] and "May not" not in gco["small"]
            plain = brains(tab, "1v1_starter")
            assert "Does not fit on this card" in plain["xl"] and "Does not fit" not in plain["large"]
        finally:
            browser.close()
    assert errors == []


# ---------- what the PC is doing ----------


def test_the_battery_as_windows_tells_it() -> None:
    class Kernel:
        def __init__(self, line: int, flag: int, percent: int, saver: int = 0) -> None:
            self.said = line, flag, percent, saver

        def GetSystemPowerStatus(self, status: Any) -> int:
            at = status._obj
            at.ACLineStatus, at.BatteryFlag, at.BatteryLifePercent, at.SystemStatusFlag = self.said
            return 1

    assert pc_state.power(Kernel(0, 1, 63, 1)) == pc_state.Power(True, True, 63, True)
    assert pc_state.power(Kernel(1, 128, 255)) == pc_state.Power(False, False, None, False), "a desktop PC"
    assert pc_state.power(Kernel(255, 255, 255)).on_battery is None


def test_the_battery_as_linux_tells_it(tmp_path: Path) -> None:
    def supply(name: str, **files: str) -> None:
        (tmp_path / name).mkdir()
        for file, text in files.items():
            (tmp_path / name / file).write_text(text + "\n", encoding="utf-8")

    supply("hid-mouse", type="Battery", scope="Device", capacity="20")
    assert pc_state.power(supplies=tmp_path).laptop is False, "a mouse's battery makes no laptop"
    supply("AC", type="Mains", online="0")
    supply("BAT0", type="Battery", capacity="41")
    assert pc_state.power(supplies=tmp_path) == pc_state.Power(True, True, 41)
    (tmp_path / "AC" / "online").write_text("1", encoding="utf-8")
    assert pc_state.power(supplies=tmp_path).on_battery is False
    assert pc_state.power(supplies=tmp_path / "none") == pc_state.Power()


def test_how_busy_the_processor_is() -> None:
    said = iter([(100.0, 1000.0), (170.0, 1100.0)])  # 70 of 100 idle
    assert pc_state.processor_busy(0, lambda: next(said), lambda s: None) == pytest.approx(0.3)
    assert pc_state.processor_busy(0, lambda: None, lambda s: None) is None

    class Kernel:
        def GetSystemTimes(self, idle: Any, kernel: Any, user: Any) -> int:
            # The kernel's time holds the idle one.
            idle._obj.value, kernel._obj.value, user._obj.value = 60, 80, 20
            return 1

    assert pc_state._processor_times(Kernel()) == (60.0, 100.0)


def test_the_cards_as_nvidias_program_tells_them() -> None:
    said = "NVIDIA GeForce RTX 3060, 50, 2048, 12288\nNVIDIA T400, [N/A], 100, 2048\n"
    first, second = pc_state.read_cards(said)
    assert first == pc_state.Card("NVIDIA GeForce RTX 3060", 0.5, 2.0**31, 12.0 * 2**30)
    assert second.busy is None and pc_state.card("NVIDIA T400", [first, second]) == second
    assert pc_state.card("", [first, second]) == first and pc_state.card("", []) == pc_state.Card()
