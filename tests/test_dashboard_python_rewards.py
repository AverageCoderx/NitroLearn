"""Rewards from Python code in the Rewards tab (`nitro.dashboard.python_rewards`): what pasted code
turns into, its mistakes in plain words, and the whole way in the page."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from browser import open_bot, open_chromium, playwright_or_skip
from nitro.dashboard.api import Api
from test_dashboard import ROOT, make_bot
from test_dashboard_home import opened, quiet

WEB = ROOT / "python" / "nitro" / "dashboard" / "web"
needs_meshes = pytest.mark.skipif(
    not (ROOT / "collision_meshes" / "soccar").is_dir(), reason="no collision meshes in NitroLearn's folder"
)
AIR = """
class InAirReward(RewardFunction):
    def get_reward(self, player, state, previous_action):
        return 1 if not player.on_ground else 0
"""
CAPPED = """
class Capped(RewardFunction):
    def __init__(self, scale, cap=1.0, quiet=False):
        self.scale = scale
        self.cap = cap
    def get_reward(self, player, state, previous_action):
        return min(self.cap, self.scale * player.boost_amount)
"""


@pytest.fixture
def api(tmp_path: Path) -> Api:
    make_bot(tmp_path / "runs", "racer")
    return quiet(Api(ROOT, tmp_path / "runs"))  # type: ignore[no-any-return]


@needs_meshes
def test_pasted_code_becomes_a_reward_that_pays_the_same(api: Api) -> None:
    (air,) = api.python_rewards("racer", AIR)["rewards"]
    assert air["block"]["terms"] == [{"when": ["not me.on_ground"], "value": "1"}]
    assert air["moments"] == 2400 and air["paid"] > 0
    body = "    def get_reward(self, player, state, action):\n        return norm(state.ball.position)\n"
    (bare,) = api.python_rewards("racer", body)["rewards"]
    assert bare["name"] == "MyReward" and bare["paid"], "a method alone, indented as it was copied"


@needs_meshes
def test_gigalearns_cpp_is_read_too(api: Api) -> None:
    code = """class HeightReward : public Reward {
public:
    float top;
    HeightReward(float top = 2000.f) : top(top) {}
    virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
        return player.pos.z / top;
    }
};"""
    (height,) = api.python_rewards("racer", code)["rewards"]
    assert height["block"]["terms"] == [{"value": "me.z", "weight": 0.0005}] and height["paid"]
    assert height["params"] == [{"name": "top", "value": 2000.0, "needed": False}]
    (cut,) = api.python_rewards("racer", code.replace("player.pos.z / top", "isFinal"))["rewards"]
    assert cut["line"] == 6 and "last" in cut["problem"]


@needs_meshes
def test_a_reward_made_with_values_asks_for_them(api: Api) -> None:
    (asks,) = api.python_rewards("racer", CAPPED)["rewards"]
    assert asks["missing"] == ["scale"] and "block" not in asks
    assert [(p["name"], p["value"], p["needed"]) for p in asks["params"]] == [
        ("scale", None, True),
        ("cap", 1.0, False),
        ("quiet", False, False),
    ]
    (made,) = api.python_rewards("racer", CAPPED, given={"Capped": {"scale": "0.5", "cap": ""}})["rewards"]
    assert made["block"]["terms"] == [{"value": "min(1, 0.5 * (me.boost / 100))"}] and made["paid"]


@pytest.mark.parametrize(
    ("code", "said"),
    [
        ("", "Paste your reward's code first"),
        ("x = 1\ny = (", "Line 2 of the code is not whole Python"),
        ("print('hello')", "There is no reward in this code"),
        ("x" * 500_000, "too much code"),
    ],
)
def test_what_is_wrong_is_said_plainly(api: Api, code: str, said: str) -> None:
    assert said in api.python_rewards("racer", code)["error"]


def test_the_line_in_the_way_is_the_pasted_one(api: Api) -> None:
    code = "\n\ndef get_reward(self, player, state, previous_action):\n    return previous_action[5]\n"
    (refused,) = api.python_rewards("racer", code)["rewards"]
    assert refused["line"] == 4 and "last controls" in refused["problem"]


@needs_meshes
def test_a_file_is_read_with_the_ones_beside_it(api: Api, tmp_path: Path) -> None:
    other = "class Other:\n    def get_reward(self, p, s, a):\n        return 1\n"
    (tmp_path / "kit.py").write_text("LIMIT = 0.5\n" + other)
    file = tmp_path / "mine.py"
    file.write_text(
        AIR.replace("return 1 if", "return LIMIT if").replace("\nclass", "from kit import LIMIT\nclass", 1)
    )
    (only,) = api.python_rewards("racer", "", str(file))["rewards"]
    assert only["name"] == "InAirReward" and only["block"]["terms"][0]["weight"] == 0.5
    assert "not there" in api.python_rewards("racer", "", str(tmp_path / "gone.py"))["error"]


def test_no_page_handler_answers_for_every_click() -> None:
    """A click or change handler that is `async` gives back a promise, never SKIP: every later one is deaf."""
    for file in WEB.glob("*.js"):
        assert not re.search(r'^on\("(click|change)", async', file.read_text(encoding="utf-8"), re.M), (
            file.name
        )


@needs_meshes
def test_the_page_reads_adds_and_shows_it(api: Api, tmp_path: Path) -> None:
    playwright = playwright_or_skip()
    errors: list[str] = []
    with playwright.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            tab.set_default_timeout(15_000)
            open_bot(tab, "racer")
            tab.click("[data-tab=rewards]")
            tab.wait_for_function("S.rw && S.rw.rewards")
            tab.click("[data-act=rw-add] >> nth=0")
            tab.click("[data-act=rw-python]")
            assert "\n    def get_reward" in tab.get_attribute("#py-code", "placeholder")
            tab.click("[data-act=py-read]")
            tab.get_by_text("Paste your reward's code first").wait_for()
            tab.fill("#py-code", AIR + CAPPED)
            tab.click("[data-act=py-read]")
            tab.get_by_text("It pays the same as your code").wait_for()
            assert "Fill in scale" in tab.locator(".py-card").nth(1).text_content()
            tab.fill("#py-1-scale", "2")
            tab.click("[data-act=py-read]")
            tab.wait_for_function("document.querySelectorAll('[data-pyadd]').length === 2")
            tab.fill("#py-w-0", "0.15")
            tab.click("[data-pyadd='0']")
            tab.get_by_text("✓ Added").wait_for()
            tab.click("#toasts >> text=Show it")
            tab.wait_for_function("document.querySelector('#modal').hidden")
        finally:
            browser.close()
    assert errors == []
    waiting = api.rewards("racer")["rewards"][-1]["view"]
    assert waiting["title"] == "in_air_reward" and float(waiting["weight"]) == 0.15
