"""The Rewards tab's folders, order and search, and a reward added only once: two blocks of the same reward
in a settings file each pay (the second as `<name>_2`), so the page and the API refuse a second copy, and a
file that has one already is warned about with a one-click fix through Apply. A reward taken out comes back as
it was. What a changed weight, a new reward and a trick's many settings show on the cards. Folders and order
are a view only, kept in the bot's folder (reward_layout.json), never in its settings file."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from browser import open_bot, open_chromium, playwright_or_skip
from nitro.dashboard import reward_layout, rewards
from nitro.dashboard.api import Api
from nitro.runs import RunFolder

ROOT = Path(__file__).parents[1]
FIVE = (
    '[[rewards]]\nname = "goal"\nweight = 10\n\n[[rewards]]\nname = "touch_ball"\n\n'
    '[[rewards]]\nname = "strong_touch"\nweight = 60\n\n[[rewards]]\nname = "air"\nweight = 0.25\n\n'
    '[[rewards]]\nname = "pickup_boost"\nweight = 10\n'
)
TWICE = (
    '[[rewards]]\nname = "touch_ball"\nweight = 10\n\n[[rewards]]\nname = "goal"\n\n'
    '[[rewards]]\nname = "touch_ball"\nweight = 3\n'
)


def make_bot(tmp_path: Path, name: str, text: str) -> RunFolder:
    settings = tmp_path / f"{name}.toml"
    settings.write_text(text, encoding="utf-8")
    return RunFolder.create(tmp_path / "runs", name, settings)


def entries(api: Api, name: str) -> list[dict[str, Any]]:
    return [{"from": e["from"], "view": e["view"]} for e in api.rewards(name)["rewards"]]


def kept_layout(folder: RunFolder) -> Any:
    return json.loads((folder.root / reward_layout.FILE).read_text(encoding="utf-8"))


def test_two_copies_of_a_reward_are_two_rewards_so_the_api_adds_none(tmp_path: Path) -> None:
    folder = make_bot(tmp_path, "d", TWICE)
    config = folder.load_settings()
    assert [(r.name, r.weight) for r in config.rewards] == [
        ("touch_ball", 10),
        ("goal", 1),
        ("touch_ball", 3),
    ]
    api = Api(ROOT, tmp_path / "runs")
    state = api.rewards("d")
    assert [e["label"] for e in state["rewards"]] == ["touch_ball", "goal", "touch_ball_2"], "each pays"
    assert state["duplicates"] == [{"name": "touch_ball", "indexes": [0, 2]}]

    listed = entries(api, "d")
    listed[1]["view"]["weight"] = 5
    assert not api.stage_rewards("d", listed).get("error"), "a file with a copy already can still be edited"
    copy = {"from": None, "view": dict(listed[1]["view"])}
    refused = api.stage_rewards("d", [*listed, copy])
    assert "'Goal' is already in this bot's rewards" in refused["error"]
    assert "error" in api.stage_rewards("d", [*listed, listed[1]]), "one block sent twice"
    assert api.rewards("d")["rewards"][1]["view"]["weight"] == 5, "the refused change left the waiting one"

    staged = api.stage_rewards("d", [listed[0], listed[1]])
    assert staged["duplicates"] == [] and "touch_ball: removed" in staged["changes"]
    assert api.apply("d")["applied"] == 2
    assert [r.name for r in folder.load_settings().rewards] == ["touch_ball", "goal"]

    group = {"name": "all_of", "parts": [{"name": "touch_ball"}, {"name": "air"}]}
    other = {"name": "all_of", "parts": [{"name": "touch_ball"}, {"name": "goal"}]}
    assert rewards.identity(group) != rewards.identity(other), "groups of other parts are other rewards"
    assert rewards.identity({**group, "parts": group["parts"][::-1]}) == rewards.identity(group)
    assert rewards.identity({"name": "all_of", "parts": []}) is None, "a group without parts yet"
    base = entries(api, "d")
    groups = [{"from": None, "view": rewards.view(view)} for view in (group, other)]
    assert not api.stage_rewards("d", base + groups).get("error")
    same = {"from": None, "view": rewards.view(group)}
    assert "'All of' is already" in api.stage_rewards("d", base + groups + [same])["error"]


def test_the_layout_file_keeps_known_rewards_once_and_refuses_bad_folders(tmp_path: Path) -> None:
    folder = make_bot(tmp_path, "l", FIVE)
    written = folder.settings.read_text(encoding="utf-8")
    api = Api(ROOT, tmp_path / "runs")
    assert api.rewards("l")["layout"] == {"folders": [], "loose": []}
    sent = {
        "folders": [
            {
                "id": "f1",
                "name": "  Ball   play ",
                "collapsed": True,
                "rewards": ["touch_ball", "nope", "goal"],
            },
            {"id": "f1", "name": "Boost", "rewards": ["goal", "pickup_boost"]},
        ],
        "loose": ["air", "touch_ball"],
    }
    kept = api.set_reward_layout("l", sent)["layout"]
    assert kept == {
        "folders": [
            {"id": "f1", "name": "Ball play", "collapsed": True, "rewards": ["touch_ball", "goal"]},
            {"id": "f2", "name": "Boost", "collapsed": False, "rewards": ["pickup_boost"]},
        ],
        "loose": ["air"],
    }
    assert kept_layout(folder) == kept and api.rewards("l")["layout"] == kept
    assert (
        "already a folder called"
        in api.set_reward_layout("l", {"folders": [{"name": "a"}, {"name": "A"}]})["error"]
    )
    assert "needs a name" in api.set_reward_layout("l", {"folders": [{"name": " "}]})["error"]
    assert kept_layout(folder) == kept, "a refused layout changes nothing"
    assert folder.settings.read_text(encoding="utf-8") == written, "the settings file is never touched"
    assert reward_layout.keys(["all_of", "goal", "all_of"]) == ["all_of", "goal", "all_of#2"]

    listed = entries(api, "l")
    api.stage_rewards("l", [e for e in listed if e["view"]["name"] != "goal"])
    assert api.rewards("l")["layout"]["folders"][0]["rewards"] == ["touch_ball", "goal"], "until Apply"
    api.apply("l")
    assert api.rewards("l")["layout"]["folders"][0]["rewards"] == ["touch_ball"]
    assert kept_layout(folder)["folders"][0]["rewards"] == ["touch_ball"], "gone from the file too"


@contextmanager
def dashboard(api: Api, height: int = 920) -> Iterator[tuple[Any, list[str], Callable[[], None]]]:
    """The dashboard's page in a headless Chromium bridged to `api`, the page's script errors, and what loads
    the page again."""
    sync_api = playwright_or_skip()
    from nitro.dashboard.app import page

    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = browser.new_page(viewport={"width": 1440, "height": height})
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
            tab.add_init_script(
                "window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});"
            )

            def load() -> None:
                tab.goto("about:blank")
                tab.set_content(page(api))

            load()
            yield tab, errors, load
        finally:
            browser.close()


def open_rewards(tab: Any) -> None:
    open_bot(tab)
    tab.click("[data-tab=rewards]")
    tab.wait_for_selector("#rw-list .reward")


def test_the_page_adds_a_reward_once_and_removes_a_copy_already_there(tmp_path: Path) -> None:
    folder = make_bot(tmp_path, "d", TWICE)
    api = Api(ROOT, tmp_path / "runs")
    with dashboard(api) as (tab, errors, _):
        open_rewards(tab)
        banner = tab.inner_text("#rw-dups")
        assert "more than once" in banner and "Touch ball" in banner and "2 copies" in banner
        assert tab.locator("[data-reward='2'] .tag.bad").inner_text().lower() == "extra copy"
        assert tab.locator("[data-reward='0'] .tag.bad").count() == 0, "the first copy is kept"

        tab.click("[data-act=rw-add]")
        tab.fill("#rw-cat-q", "goal")
        item = tab.locator("#rw-catalog [data-rwjump=goal]")
        assert (
            "Added" in (item.text_content() or "")
            and tab.locator("#rw-catalog [data-rwadd=goal]").count() == 0
        )
        assert tab.locator("#rw-catalog mark.hit").count() > 0, "the match is marked"
        item.click()
        tab.wait_for_selector("#modal", state="hidden")
        tab.wait_for_selector("[data-reward='1'].flash")
        assert tab.locator("[data-rwkey=goal]").count() == 1, "no copy added"
        assert not api.rewards("d")["pending"]

        copy = "{from: null, view: JSON.parse(JSON.stringify(S.rw.rewards[1].view))}"
        tab.evaluate(f"S.rw.rewards.push({copy}); stageRewards()")
        tab.wait_for_selector(".toast.bad >> text=already in this bot's rewards")
        assert not api.rewards("d")["pending"], "the API refused what the page sent"
        tab.evaluate("S.rw = null; renderRewards(document.querySelector('#tab'))")
        tab.wait_for_selector("#rw-dups >> text=Remove the extra copy")

        tab.click("#rw-dups >> text=Remove the extra copy")
        tab.wait_for_selector("#pending:not([hidden])")
        tab.wait_for_function("!document.querySelector('#rw-dups .banner')")
        assert folder.settings.read_text(encoding="utf-8") == TWICE, "waits for Apply"
        tab.click("[data-act=apply]")
        tab.click("[data-act=apply-go]")
        tab.wait_for_selector("#pending", state="hidden")
        assert [(r.name, r.weight) for r in folder.load_settings().rewards] == [
            ("touch_ball", 10),
            ("goal", 1),
        ]
    assert errors == []


def write_metrics(folder: RunFolder, labels: tuple[str, ...]) -> None:
    with folder.metrics.open("w", newline="", encoding="utf-8") as handle:
        out = csv.writer(handle)
        out.writerow(
            ["agent_steps", "iteration", "steps_per_second", *(f"paid_abs_{label}" for label in labels)]
        )
        for i in range(1, 60):
            out.writerow([i * 1000, i, 1000.0, *(0.2 for _ in labels)])


def test_folders_moves_and_the_search_in_the_page(tmp_path: Path) -> None:
    folder = make_bot(tmp_path, "f", FIVE)
    write_metrics(folder, ("goal", "touch_ball", "strong_touch", "air", "pickup_boost"))
    written = folder.settings.read_text(encoding="utf-8")
    api = Api(ROOT, tmp_path / "runs")

    def ball() -> list[str]:
        return list(kept_layout(folder)["folders"][0]["rewards"])

    def shown(where: str) -> list[str]:
        return list(tab.eval_on_selector_all(f"{where} .reward", "els => els.map(e => e.dataset.rwkey)"))

    with dashboard(api, height=1800) as (tab, errors, reload):
        open_rewards(tab)
        tab.click("#rw-tools")
        tab.click("[data-act=rw-folder-new]")
        tab.fill("#rw-folder-name", "Ball")
        tab.click("[data-act=rw-folder-go]")
        tab.wait_for_selector("[data-rwfolder=f1] >> text=Empty")
        assert kept_layout(folder)["folders"] == [
            {"id": "f1", "name": "Ball", "collapsed": False, "rewards": []}
        ]

        tab.click("[data-rwmove=touch_ball]")
        tab.click(".rw-menu [data-to=f1]")
        tab.wait_for_selector("[data-rwfolder=f1] [data-rwkey=touch_ball]")
        assert ball() == ["touch_ball"]
        assert tab.evaluate("document.activeElement.dataset.rwgrip") == "touch_ball", "the focus stays on it"

        tab.drag_and_drop("[data-rwgrip=strong_touch]", "[data-rwfolder=f1] .rw-folder-head")
        tab.wait_for_function("document.querySelectorAll('[data-rwfolder=f1] .reward').length === 2")
        assert ball() == ["touch_ball", "strong_touch"] == shown("[data-rwfolder=f1]")
        tab.drag_and_drop(
            "[data-rwgrip=strong_touch]", "[data-rwkey=touch_ball]", target_position={"x": 300, "y": 4}
        )
        tab.wait_for_function(
            "document.querySelector('[data-rwfolder=f1] .reward').dataset.rwkey === 'strong_touch'"
        )
        assert ball() == ["strong_touch", "touch_ball"]
        tab.drag_and_drop(
            "[data-rwgrip=pickup_boost]", "[data-rwkey=goal]", target_position={"x": 300, "y": 4}
        )
        tab.wait_for_function("document.querySelector('.rw-loose .reward').dataset.rwkey === 'pickup_boost'")
        assert kept_layout(folder)["loose"] == ["pickup_boost", "goal", "air"]

        tab.focus("[data-rwgrip=touch_ball]")
        tab.keyboard.press("ArrowUp")
        tab.wait_for_function(
            "document.querySelector('[data-rwfolder=f1] .reward').dataset.rwkey === 'touch_ball'"
        )
        assert ball() == ["touch_ball", "strong_touch"]
        tab.keyboard.press("ArrowUp")  # the top already: stays
        tab.click("[data-rwmove=strong_touch]")
        assert tab.locator(".rw-menu [data-rwmv=down]").is_disabled(), "the last of its folder"
        tab.click(".rw-menu [data-rwmv=up]")
        tab.wait_for_function(
            "document.querySelector('[data-rwfolder=f1] .reward').dataset.rwkey === 'strong_touch'"
        )
        tab.focus("[data-rwgrip=strong_touch]")
        tab.keyboard.press("ArrowDown")
        tab.wait_for_function(
            "document.querySelector('[data-rwfolder=f1] .reward').dataset.rwkey === 'touch_ball'"
        )

        tab.click("[data-rwfolderrename=f1]")
        tab.fill("#rw-folder-name", "Ball control")
        tab.keyboard.press("Enter")
        tab.wait_for_selector("[data-rwfolder=f1] .rw-fold >> text=Ball control")
        tab.click("#rw-tools")
        tab.click("[data-act=rw-folder-new]")
        tab.fill("#rw-folder-name", "ball CONTROL")
        tab.click("[data-act=rw-folder-go]")
        tab.wait_for_selector(".toast.bad >> text=already a folder called")
        tab.click("[data-close]")

        tab.click("[data-rwmove=pickup_boost]")
        tab.click(".rw-menu [data-rwmv=new]")
        tab.fill("#rw-folder-name", "Boost")
        tab.click("[data-act=rw-folder-go]")
        tab.wait_for_selector("[data-rwfolder=f2] [data-rwkey=pickup_boost]")
        assert "Ball control" in (tab.text_content("#rw-aside .share:has-text('Touch ball') .rw-in") or ""), (
            "its tag"
        )

        tab.click("[data-rwfold=f1]")
        tab.wait_for_selector("[data-rwfolder=f1].closed")
        assert tab.locator("[data-rwfolder=f1] .reward").count() == 0
        assert kept_layout(folder)["folders"][0]["collapsed"] is True

        reload()
        open_rewards(tab)
        assert tab.locator("[data-rwfolder=f1].closed").count() == 1, "still closed after a reload"
        assert "2 rewards" in (tab.text_content("[data-rwfolder=f1] .rw-fold") or "")
        assert shown("[data-rwfolder=f2]") == ["pickup_boost"] and shown(".rw-loose") == ["goal", "air"]

        tab.fill("#rw-search", "touch")
        tab.wait_for_selector("[data-rwfolder=f1]:not(.closed) [data-rwkey=touch_ball]")
        assert shown("#rw-list") == ["touch_ball", "strong_touch"], "the other folder and the rest hide"
        assert tab.locator("[data-rwfolder=f2]").count() == 0
        assert tab.inner_text("[data-rwkey=touch_ball] .title mark.hit") == "Touch"
        tab.press("#rw-search", "Escape")
        tab.wait_for_selector("[data-rwfolder=f1].closed")
        assert tab.input_value("#rw-search") == "" and shown("#rw-list") == ["pickup_boost", "goal", "air"]
        tab.fill("#rw-search", "boost")  # the folder's name: all of it
        tab.wait_for_selector("[data-rwfolder=f2] mark.hit")

        tab.fill("#rw-search", "")
        tab.click("[data-rwfolderdel=f2]")
        tab.wait_for_function("!document.querySelector('[data-rwfolder=f2]')")
        assert [f["name"] for f in kept_layout(folder)["folders"]] == ["Ball control"]
        assert shown(".rw-loose") == ["goal", "air", "pickup_boost"], "back out of any folder"
        assert folder.settings.read_text(encoding="utf-8") == written, "folders never touch the settings"

        tab.click("[data-act=rw-add]")
        tab.fill("#rw-cat-q", "demo")
        tab.click("[data-rwadd=demo]")
        tab.wait_for_function(
            "[...document.querySelectorAll('.rw-loose .reward')].pop().dataset.rwkey === 'demo'"
        )
        tab.click("[data-rwfold=f1]")
        tab.click("[data-rwkey=strong_touch] [data-rwdel]")
        tab.wait_for_function("!document.querySelector('[data-rwkey=strong_touch]')")
        tab.click("[data-act=apply]")
        tab.click("[data-act=apply-go]")
        tab.wait_for_selector("#pending", state="hidden")
        tab.wait_for_selector("[data-rwfolder=f1] [data-rwkey=touch_ball]")
        assert ball() == ["touch_ball"], "a reward removed from the settings leaves its folder"
        assert [r.name for r in folder.load_settings().rewards] == [
            "goal",
            "touch_ball",
            "air",
            "pickup_boost",
            "demo",
        ]
    assert errors == []


def names(tab: Any) -> list[str]:
    return list(tab.evaluate("S.rw.rewards.map(e => e.view.name)"))


def set_box(tab: Any, box: str, value: str) -> None:
    tab.fill(box, value)
    tab.press(box, "Enter")
    tab.evaluate("rwChain")


def test_a_removed_reward_comes_back_with_its_weight_by_undo_or_by_adding_it_again(tmp_path: Path) -> None:
    make_bot(tmp_path, "u", FIVE)
    make_bot(tmp_path, "other", FIVE)
    api = Api(ROOT, tmp_path / "runs")
    order = ["goal", "touch_ball", "strong_touch", "air", "pickup_boost"]
    with dashboard(api) as (tab, errors, _):
        open_bot(tab, "u")
        tab.click("[data-tab=rewards]")
        set_box(tab, "#rw-2-weight", "70")
        tab.click("[data-rwkey=strong_touch] [data-rwdel]")
        tab.wait_for_function("S.data.reward_changes.join() === 'strong_touch: removed'")
        tab.click(".toast:has-text('Strong touch removed') >> text=Undo")
        tab.wait_for_function("S.data.reward_changes.join() === 'strong_touch: weight 60 -> 70'")
        assert names(tab) == order and tab.input_value("#rw-2-weight") == "70"
        assert tab.locator(".toast:has-text('Strong touch removed')").count() == 0

        def add(name: str) -> None:
            tab.click("[data-act=rw-add]")
            tab.fill("#rw-cat-q", name)
            tab.click(f"[data-rwadd={name}]")
            tab.wait_for_selector(f"[data-rwkey={name}].flash")

        tab.click("[data-rwkey=strong_touch] [data-rwdel]")
        tab.wait_for_function("S.data.reward_changes.join() === 'strong_touch: removed'")
        add("strong_touch")
        assert api.rewards("u")["changes"] == ["strong_touch: weight 60 -> 70"], "not added and removed"
        assert names(tab) == order
        tab.click(".toast:has-text('Strong touch removed') >> text=Undo")
        tab.wait_for_selector(".toast.bad:has-text('Too late to undo')")
        assert names(tab) == order, "never a second copy"

        # Kept by this window only while it waits: a window opened since brings it back as the file has it.
        tab.click("[data-rwkey=air] [data-rwdel]")
        tab.wait_for_function("S.data.reward_changes.includes('air: removed')")
        open_bot(tab, "other")
        open_bot(tab, "u")
        tab.click("[data-tab=rewards]")
        tab.wait_for_selector("#rw-list .reward")
        add("air")
        assert api.rewards("u")["changes"] == ["strong_touch: weight 60 -> 70"]
        tab.click("[data-rwkey=air] [data-rwdel]")
        tab.click("[data-act=discard]")
        tab.click("[data-act=discard-go]")
        tab.wait_for_selector("#pending", state="hidden")
        tab.wait_for_selector("#rw-list .reward")
        left = tab.locator(".toast:has-text('Air removed')").count()
        assert left == 0, "discarded: nothing is left to take back"
        assert names(tab) == order and not api.rewards("u")["pending"]
    assert errors == []


def test_a_set_loaded_instead_changes_the_rewards_the_bot_has_already(tmp_path: Path) -> None:
    text = (
        '[[rewards]]\nname = "goal"\nweight = 150\n\n[[rewards]]\nname = "flip_reset"\nweight = 20\n'
        "min_ball_height = 500\n\n"
        '[[rewards]]\nname = "velocity_player_to_ball"\nweight = 4\n'
    )
    folder = make_bot(tmp_path, "s", text)
    api = Api(ROOT, tmp_path / "runs")
    ident = next(f["id"] for f in api.resources()["files"] if "air_dribble_bot" in f["path"])
    with dashboard(api) as (tab, errors, _):
        open_rewards(tab)
        tab.evaluate("id => useRewardSet(id, 'replace')", ident)
        tab.wait_for_selector("#pending:not([hidden])")
        assert api.rewards("s")["changes"] == [
            "flip_reset: weight 20 -> 5",
            "flip_reset: min ball height 500 -> its default",
            "velocity_player_to_ball: weight 4 -> 0.5",
            "air_dribble: added, weight 10",
            "goal: removed",
        ]
        assert tab.locator("[data-rwkey=flip_reset] [data-rwundo]").count() == 1
        tab.click("[data-act=apply]")
        tab.click("[data-act=apply-go]")
        tab.wait_for_selector("#pending", state="hidden")
    assert errors == []
    after: Any = folder.load_settings().rewards
    assert [(r.name, r.weight) for r in after] == [
        ("flip_reset", 5),
        ("velocity_player_to_ball", 0.5),
        ("air_dribble", 10),
    ]
    assert dict(after[0].settings) == {}, "nothing of the bot's own is left"


def test_a_changed_weight_shows_its_likely_share(tmp_path: Path) -> None:
    folder = make_bot(tmp_path, "g", FIVE)
    write_metrics(folder, ("goal", "touch_ball", "strong_touch", "air", "pickup_boost"))  # a fifth each
    api = Api(ROOT, tmp_path / "runs")
    said = "[data-rwkey=strong_touch] .rw-say"
    with dashboard(api) as (tab, errors, _):
        open_rewards(tab)
        assert tab.locator(".rw-say").count() == 0, "nothing changed: nothing to guess"
        set_box(tab, "#rw-2-weight", "180")
        assert tab.text_content(said) == "20% → about 43% of all reward, if it plays the same."
        assert "not in these numbers yet" in tab.inner_text("#rw-aside")
        tab.uncheck("#rw-0-enabled")
        tab.evaluate("rwChain")
        assert "about 50%" in tab.text_content(said), "one switched off is left out"
        tab.click("[data-act=rw-add]")
        tab.fill("#rw-cat-q", "demo")
        tab.click("[data-rwadd=demo]")
        tab.wait_for_selector("[data-rwkey=demo]")
        unknown = "Its new share is not known yet, because {}. Press Try these rewards to see it."
        assert tab.text_content(said) == unknown.format("Demo is new")
        tab.check("[data-rwkey=air] [data-k='zero_sum.on']")
        tab.evaluate("rwChain")
        both = "Demo is new and because of what you changed on Air"
        assert tab.text_content(said) == unknown.format(both)
        assert tab.text_content("[data-rwkey=demo] .rw-say") == "Weight: the starter mix uses 80."
        assert tab.input_value("#rw-5-weight") == "1", "shown, never filled in"
        set_box(tab, "#rw-2-weight", "1.5.2")
        assert tab.locator(said).count() == 0
    assert errors == []


def test_a_try_says_when_the_rewards_changed_since(tmp_path: Path) -> None:
    folder = make_bot(tmp_path, "t", FIVE)
    checks = folder.root / "reward_checks"
    checks.mkdir()
    api = Api(ROOT, tmp_path / "runs")
    (checks / "20260101-000000.rewards.toml").write_text(FIVE, encoding="utf-8")
    ranked = [{"label": "goal", "share": 1, "paid_per_step": 1, "size_per_step": 1, "paid_per_minute": 1}]
    done = {"finished": True, "ranked": ranked, "bot": "t", "saved_steps": 1000, "agent_steps": 0}
    (checks / "20260101-000000.json").write_text(json.dumps(done), encoding="utf-8")
    assert api.reward_check("t")["changed"] is False
    with dashboard(api) as (tab, errors, _):
        open_rewards(tab)
        tab.wait_for_selector("#rw-try .share")
        assert "changed since" not in tab.inner_text("#rw-try")
        set_box(tab, "#rw-2-weight", "180")
        tab.wait_for_selector("#rw-try >> text=The rewards changed since this try.")
        set_box(tab, "#rw-2-weight", "60")
        tab.wait_for_function("!document.querySelector('#rw-try').textContent.includes('changed since')")
    assert errors == []


def test_a_reward_with_many_settings_shows_the_changed_ones_first(tmp_path: Path) -> None:
    text = '[[rewards]]\nname = "goal"\n\n[[rewards]]\nname = "flip_reset"\nmin_ball_height = 500\n'
    make_bot(tmp_path, "m", text)
    api = Api(ROOT, tmp_path / "runs")
    card = "[data-rwkey=flip_reset]"
    boxes = f"{card} [data-k^='params.']"
    height = f"{card} [data-k='params.min_ball_height']"
    count = len(next(k for k in rewards.catalog() if k["name"] == "flip_reset")["params"])
    with dashboard(api) as (tab, errors, _):
        open_rewards(tab)
        assert tab.locator(boxes).count() == 1 and tab.input_value(height) == "500"
        assert tab.locator(f"{card} [data-k=weight]").count() == 1
        set_box(tab, height, "300")  # its default: the box stays under the cursor
        assert tab.locator(height).count() == 1
        tab.click(f"{card} >> text=Show {count - 1} more settings")
        assert tab.locator(boxes).count() == count
        set_box(tab, f"{card} [data-k='params.goal_reward']", "1.5.2")
        tab.wait_for_selector(f"{card} >> text=Goal reward: must be a number")
        tab.click(f"{card} >> text=Show fewer settings")
        shown = tab.eval_on_selector_all(boxes, "els => els.map(e => e.dataset.k)")
        assert shown == ["params.goal_reward"], "the one with a problem stays in sight"
        assert tab.locator("[data-rwkey=goal] [data-rwmore]").count() == 0
    assert errors == []


def test_the_search_finds_the_words_players_use(tmp_path: Path) -> None:
    make_bot(tmp_path, "w", '[[rewards]]\nname = "touch_ball"\n')
    api = Api(ROOT, tmp_path / "runs")

    def found(query: str) -> list[str]:
        tab.fill("#rw-cat-q", query)
        picks = "#rw-catalog .catalog-item [data-rwadd], #rw-catalog [data-rwjump]"
        return list(
            tab.eval_on_selector_all(picks, "els => els.map(e => e.dataset.rwadd || e.dataset.rwjump)")
        )

    with dashboard(api) as (tab, errors, _):
        open_rewards(tab)
        tab.click("[data-act=rw-add]")
        assert found("GoalReward")[0] == "goal", "the best title first"
        assert found("VelocityPlayerToBall")[0] == "velocity_player_to_ball"
        assert found("TouchBall")[0] == "touch_ball" and found("ball touch")
        assert "velocity_ball_to_goal" in found("shoot")
        assert "it has a Shot block" in tab.inner_text("#rw-catalog")
        assert {"last_man", "out_of_position"} <= set(found("defend"))
        assert {"last_man", "out_of_position"} <= set(found("goalie"))
        assert found("jump")[0] == "jump_touch", "by its name, whatever group it is in"
        assert "save_boost" in found("save")
        assert "No reward pays for making a save yet." in tab.inner_text("#rw-catalog")
        for word in ("save", "flicks", "aerial", "dribble"):
            found(word)
            assert tab.locator("#rw-catalog .rw-none [data-act=rw-teach]").count() == 1, word
        found("strong touch")
        marks = tab.locator("[data-rwadd=strong_touch] b mark").all_inner_texts()
        assert marks == ["Strong touch"]
        found("touch strong")
        assert tab.locator("[data-rwadd=strong_touch] b mark").all_inner_texts() == ["Strong", "touch"]

        assert found("zzz") == [] and "Nothing by that name." in tab.inner_text("#rw-catalog")
        tab.click("#rw-catalog >> text=Show all")
        assert tab.input_value("#rw-cat-q") == "" and tab.locator("[data-rwadd=goal]").count() == 1
        found("zzz")
        tab.click("#rw-catalog >> text=Build your own (no code)")
        tab.wait_for_selector("[data-rwkey=my_reward]")

        # What the file says of a trick is behind More's exact explanation, and still found.
        tab.click("[data-act=rw-add]")
        assert "reset_musty_pose_shaping" in found("potential-based shaping")
        assert "Taken back if no musty" in tab.inner_text("[data-rwadd=reset_musty_pose_shaping] .about")
        tab.click("[data-rwcatmore=reset_musty_pose_shaping]")
        tab.click("[data-rwcatnerd=reset_musty_pose_shaping]")
        assert "potential-based shaping" in tab.inner_text("#rw-catalog .nerd >> nth=0")
    assert errors == []


def test_the_shares_are_one_press_away_in_a_narrow_window(tmp_path: Path) -> None:
    write_metrics(make_bot(tmp_path, "n", FIVE), ("goal", "touch_ball", "strong_touch", "air"))
    with dashboard(Api(ROOT, tmp_path / "runs")) as (tab, errors, _):
        open_rewards(tab)
        assert not tab.is_visible("[data-act=rw-shares]"), "beside the list already"
        tab.set_viewport_size({"width": 1100, "height": 700})
        tab.click("[data-act=rw-shares]")
        below = "document.querySelector('#band').getBoundingClientRect().bottom"
        tab.wait_for_function(
            f"document.querySelector('#rw-aside').getBoundingClientRect().top < {below} + 60"
        )
        assert tab.evaluate(f"document.querySelector('#rw-aside').getBoundingClientRect().top >= {below}")
    assert errors == []


def test_apply_goes_to_the_reward_to_fix(tmp_path: Path) -> None:
    folder = make_bot(tmp_path, "p", FIVE)
    api = Api(ROOT, tmp_path / "runs")
    with dashboard(api) as (tab, errors, reload):
        open_rewards(tab)
        set_box(tab, "#rw-3-weight", "half")
        dot = "Weight: must be a number (like 0.5), but is 'half'"
        assert tab.text_content("[data-rwkey=air] .rw-problems") == dot
        for again in (False, True):  # with the rewards loaded, then in a window that has not read them yet
            if again:
                reload()
                open_bot(tab)
            tab.click("[data-tab=settings]")
            tab.click("[data-act=apply]")
            tab.click("[data-act=apply-go]")
            tab.wait_for_selector("[data-rwkey=air].flash")
            assert tab.locator("#modal").is_hidden()
            assert tab.locator(".toast.bad").all_inner_texts() == ["Air: fix its weight first."]
    assert errors == [] and folder.settings.read_text(encoding="utf-8") == FIVE


def test_apply_asks_python_not_the_pages_old_rewards(tmp_path: Path) -> None:
    broken = FIVE.replace("weight = 0.25", 'weight = "abc"')
    folder = make_bot(tmp_path, "p", FIVE)
    api = Api(ROOT, tmp_path / "runs")
    assert api.stage("p", "run.seed", "7") == {"pending": {"run.seed": 7}}
    folder.settings.write_text(broken, encoding="utf-8")

    def press_apply() -> None:
        tab.click("[data-act=apply]")
        tab.click("[data-act=apply-go]")

    with dashboard(api) as (tab, errors, _):
        open_rewards(tab)
        assert "Weight" in tab.inner_text("[data-rwkey=air] .rw-problems")
        # Another reward broke outside the app since: the jump goes to that one.
        folder.settings.write_text(FIVE.replace("weight = 60", 'weight = "abc"'), encoding="utf-8")
        press_apply()
        tab.wait_for_selector("[data-rwkey=strong_touch].flash")
        assert tab.locator(".toast.bad").all_inner_texts() == ["Strong touch: fix its weight first."]
        assert tab.locator("[data-rwkey=air] .rw-problems").count() == 0
        folder.settings.write_text(FIVE, encoding="utf-8")
        press_apply()
        tab.wait_for_selector("#pending", state="hidden")
        assert tab.locator("#modal").is_hidden()
    assert errors == []
    assert folder.load_settings().run.seed == 7


def test_a_reward_taken_out_and_applied_comes_back_as_it_was_and_old_shares_say_so(tmp_path: Path) -> None:
    folder = make_bot(tmp_path, "p", FIVE)
    write_metrics(folder, ("goal", "strong_touch"))
    api = Api(ROOT, tmp_path / "runs")
    assert api.reward_shares("p", 60)["older"] is False
    name, weight = "strong_touch", 17
    with dashboard(api) as (tab, errors, _):
        open_rewards(tab)
        views = api.rewards("p")["rewards"]
        at = next(i for i, e in enumerate(views) if e["view"]["name"] == name)
        set_box(tab, f"#rw-{at}-weight", str(weight))
        tab.click(f"[data-rwdel='{at}']")
        tab.click("#pending [data-act=apply]")
        tab.click("[data-act=apply-go]")
        tab.wait_for_selector(".toast >> text=Applied")
        tab.click("[data-act=rw-add]")
        tab.click(f"#rw-catalog [data-rwadd={name}]")
        tab.wait_for_selector(".toast >> text=is back, with the weight and settings it had")
        tab.wait_for_function("(S.rw.changes || []).length")
    assert errors == []
    back = next(e["view"] for e in api.rewards("p")["rewards"] if e["view"]["name"] == name)
    assert float(back["weight"]) == weight
    assert api.reward_shares("p", 60)["older"] is True


def test_an_undo_under_waiting_changes_breaks_nothing_and_says_so(tmp_path: Path) -> None:
    make_bot(tmp_path, "u", FIVE)
    api = Api(ROOT, tmp_path / "runs")
    with dashboard(api) as (tab, errors, _):
        open_rewards(tab)
        tab.click("[data-rwdel] >> nth=1")
        tab.click("#pending [data-act=apply]")
        tab.click("[data-act=apply-go]")
        tab.wait_for_selector(".toast >> text=Applied")
        tab.click("[data-rwdel] >> nth=0")
        tab.wait_for_selector("#pending:not([hidden])")
        tab.click(".toast:has-text('Applied') >> text=Undo")
        tab.wait_for_timeout(600)
        tab.click("[data-act=rw-add]")
        tab.click("#rw-catalog .catalog-pick[data-rwadd] >> nth=0")
        tab.wait_for_selector("text=an Undo does that too")
    assert errors == []


def test_apply_leaves_the_page_where_it_was_read(tmp_path: Path) -> None:
    make_bot(tmp_path, "h", FIVE)
    api = Api(ROOT, tmp_path / "runs")
    with dashboard(api, height=600) as (tab, errors, _):
        open_rewards(tab)
        tab.click("[data-act=rw-add]")
        tab.click("#rw-catalog [data-rwadd=behind_ball]")
        card = "[data-rwkey=behind_ball]"
        tab.wait_for_function("scrollY > 200")
        tab.click("#pending [data-act=apply]")
        tab.click("[data-act=apply-go]")
        tab.wait_for_selector("#pending", state="hidden")
        tab.wait_for_selector(card)
        tab.wait_for_timeout(700)
        place = tab.evaluate(f"document.querySelector('{card}').getBoundingClientRect().y")
        assert 0 < place < 600, "the new reward is still in sight"
        assert tab.evaluate("document.body.style.minHeight") == ""
    assert errors == []
