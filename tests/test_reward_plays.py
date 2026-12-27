"""Show me a play (`nitro.reward_plays`): the moments one reward pays most, in real games and in the bot's
own, and in words what the car does then."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from browser import open_chromium, playwright_or_skip
from nitro import recordings, reward_plays
from nitro.dashboard import rewards
from nitro.dashboard.api import Api
from nitro.viewer import recording as layouts
from test_dashboard_home import opened
from test_watch import NEEDS_MESHES, saved_run

ROOT = Path(__file__).parents[1]
CATALOG = {kind["name"]: kind for kind in rewards.catalog()}


def view(name: str, weight: Any = 1) -> dict[str, Any]:
    return rewards.view({"name": name, "weight": weight})


def game(seconds: float, pay: np.ndarray, place: Any) -> dict[str, Any]:
    """A made-up recording, 15 steps and frames a second: `pay` [steps, cars] of a reward called "it", each
    car where `place(car, t)` says: (place, speed, forward, on the ground); the ball rests in the middle."""
    steps, cars = pay.shape
    frames = np.zeros((steps, layouts.width(cars)))
    frames[:, 3] = 93
    for car in range(cars):
        at = layouts.HEAD + car * layouts.CAR
        frames[:, at] = car % 2
        frames[:, at + 12] = 1  # the roof up
        for s in range(steps):
            spot, speed, forward, ground = place(car, s / 15)
            frames[s, at + 1 : at + 4], frames[s, at + 4 : at + 7] = spot, speed
            frames[s, at + 7 : at + 10], frames[s, at + 17] = forward, int(ground)
    timeline = {"labels": ["it"], "frames": list(range(steps)), "pay": layouts.pack_floats(pay[:, None, :])}
    return layouts.data(frames, fps=15, pads=[], decisions=[], decisions_per_second=15, rewards=timeline)


def test_the_moments_are_the_best_paid_ones_apart_from_each_other_and_at_their_peak() -> None:
    seconds = np.arange(600) / 15
    pay = np.zeros((600, 2))
    pay[100, 1], pay[102, 1] = 1, 5  # one play: placed at its biggest step
    pay[130, 0] = 4  # 2 seconds later: the same scene
    pay[300, 0] = 3
    pay[500, 1] = 0.2  # not worth showing
    pay[400, 0] = -9  # a charge is no pay
    found = reward_plays.moments(pay, seconds)
    assert [(round(m.seconds * 15), m.car, m.pay) for m in found] == [(102, 1, 6.0), (300, 0, 3.0)]
    assert reward_plays.moments(np.zeros((30, 2)), seconds[:30]) == []
    assert reward_plays.moments(np.zeros((0, 2)), seconds[:0]) == []


def test_a_reward_paid_all_the_time_shows_the_longest_stretch() -> None:
    pay = np.zeros((900, 1))
    pay[30:60] = 1  # 2 seconds
    pay[300:450] = 1  # 10 seconds
    first = reward_plays.moments(pay, np.arange(900) / 15)[0]
    assert 20 <= first.seconds <= 30


def test_circles_standing_and_a_parked_ball_are_named_and_a_drive_is_not() -> None:
    pay = np.ones((450, 1))

    def circles(car: int, t: float) -> Any:
        a = 3 * t
        return (1500 * np.cos(a), 1500 * np.sin(a), 17), (900, 0, 0), (-np.sin(a), np.cos(a), 0), True

    def stands(car: int, t: float) -> Any:
        return (300, 0, 17), (0, 0, 0), (1, 0, 0), True

    def drives(car: int, t: float) -> Any:
        return (0, -4000 + 270 * t, 17), (0, 1400, 0), (0, 1, 0), True

    said = " ".join(reward_plays.signs(game(30, pay, circles), "it"))
    assert "driving in circles" in said and "standing" not in said
    said = " ".join(reward_plays.signs(game(30, pay, stands), "it"))
    assert "standing almost still" in said and "beside a ball that goes nowhere" in said
    assert reward_plays.signs(game(30, pay, drives), "it") == []


def test_the_words_name_what_the_car_does_only_while_it_is_paid() -> None:
    pay = np.zeros((450, 1))
    pay[300:] = 1

    def flies(car: int, t: float) -> Any:
        up = t >= 20
        return (3000, 3000, 900 if up else 17), (0, 1000, 0), (0, 1, 0), not up

    words = reward_plays.told(game(30, pay, flies), "it")
    assert words == ["100% of its pay comes while the car is in the air (33% of the time)."]


def test_the_share_of_the_time_counts_what_is_paid_not_what_is_charged() -> None:
    pay = np.full((100, 1), -1.0)
    pay[:30] = 1
    data = game(7, pay, lambda car, t: ((0, 0, 17), (0, 0, 0), (1, 0, 0), True))
    assert reward_plays.focused(data, "it", own=True)["focus"]["paid"] == 0.3


@NEEDS_MESHES
def test_real_games_show_a_reward_and_a_move_nobody_made_is_said_so(tmp_path: Path) -> None:
    if not recordings.bundled_recordings():
        pytest.skip("RocketSim's recordings are not here (the core was not built from source)")
    folder = saved_run(tmp_path)
    file = tmp_path / "one.toml"
    file.write_text(rewards.written("", [{"from": None, "view": view("strong_touch", 60)}]), encoding="utf-8")
    out = reward_plays.show(folder, file, say=lambda line: None)
    assert out["found"] and out["games"] == 5 and out["seconds"] > 600
    best = [m["pay"] for m in out["focus"]["moments"]]
    assert len(best) == 5 and best == sorted(best, reverse=True)
    data = layouts.load(folder.root / recordings.PLAY)
    assert data["focus"] == out["focus"] and data["rewards"]["labels"] == ["strong_touch"]
    file.write_text(rewards.written("", [{"from": None, "view": view("wizard_flick", 9)}]), encoding="utf-8")
    assert reward_plays.show(folder, file, say=lambda line: None)["found"] is False


@NEEDS_MESHES
def test_the_page_opens_the_play_and_the_bots_own_game(tmp_path: Path) -> None:
    if not recordings.bundled_recordings():
        pytest.skip("RocketSim's recordings are not here (the core was not built from source)")
    folder = saved_run(tmp_path, 1000)
    before = folder.settings.read_bytes()
    api = Api(ROOT, folder.root.parent)
    name = folder.root.name
    errors: list[str] = []
    graphics = ("--no-proxy-server", "--use-gl=swiftshader", "--enable-unsafe-swiftshader")
    with playwright_or_skip().sync_playwright() as p:
        browser = open_chromium(p, graphics)
        try:
            tab = opened(browser, api, errors)
            tab.click("#main [data-bot] >> nth=0")
            tab.click("[data-tab=rewards]")
            tab.click("[data-rwplay='0']")
            tab.wait_for_selector(".nv-moments-go >> nth=0", timeout=60_000)
            tab.wait_for_function("NV.moments.state.at === 0")
            tab.click(".nv-moments-go >> nth=1")
            at = tab.evaluate(
                "[NV.player.t, NV.cams.car, NV.moments.focus.moments[1], NV.moments.focus.lead]"
            )
            assert abs(at[0] - max(0, at[2]["t"] - at[3])) < 1 and at[1] == at[2]["car"]
            tab.keyboard.press("Escape")
            label = api.rewards(name)["rewards"][0]["label"]
            assert api.reward_play(name, None, label, True) == {"started": True}
            assert "already" in api.reward_play(name, view("air"))["error"], "one search at a time"
            deadline = time.monotonic() + 60
            while (now := api.reward_play_state(name))["state"] == "running":
                assert time.monotonic() < deadline
                tab.wait_for_timeout(200)
        finally:
            browser.close()
    assert errors == [] and now["state"] == "done" and now["own"], json.dumps(now)
    assert folder.settings.read_bytes() == before, "nothing of the bot changes"
    assert "not in this bot's rewards" in api.reward_play(name, None, "gone", True)["error"]
