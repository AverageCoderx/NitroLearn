"""The large chart window: the points of a part of a long run come from the part's own rows, two bots line
up by their agent steps, and the page's zoom, keys and comparison work and say what does not compare."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from browser import open_bot, open_chromium, playwright_or_skip
from nitro import settings_history
from nitro.dashboard import app, bots, livery
from nitro.dashboard.api import Api
from nitro.runs import RunFolder
from test_dashboard import TINY, make_bot
from test_dashboard_bot import opened


def trained(folder: RunFolder, rows: int, each: int = 1000, first: float = 0.0) -> None:
    """`rows` rounds of `each` steps: the reward climbs by 1 a round from `first`, `now_and_then` is written
    every tenth round, a goal's share of the pay is a quarter."""
    header = (
        "agent_steps,iteration,steps_per_second,reward_per_step,paid_abs_goal,paid_abs_air,now_and_then\n"
    )
    lines = [f"{i * each},{i},100,{first + i},1,3,{i if i % 10 == 0 else ''}\n" for i in range(1, rows + 1)]
    folder.metrics.write_text(header + "".join(lines), encoding="utf-8")


def test_a_part_shows_the_rounds_the_whole_chart_leaves_out(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    folder = make_bot(runs, "long")
    trained(folder, 60_000)
    api = Api(tmp_path, runs)
    whole = api.bot_chart("long", "reward_per_step")
    small = api.bot_charts("long", "all", ["reward_per_step"])
    assert whole["points"] == small["series"]["reward_per_step"], "the small chart's line and number"
    assert whole["detail"] is None
    m = bots.metrics(folder)
    assert 1_001 not in m.rows_from(0), "an old round is not kept for the charts"
    reads: list[int] = []
    parse = m._parse
    m._parse = lambda wanted: reads.extend(wanted) or parse(wanted)  # type: ignore[method-assign, func-returns-value]

    near = api.bot_chart("long", "reward_per_step", "all", [1_000_500, 1_020_000])
    assert near["every"] and near["points"] == whole["points"]
    assert near["detail"] == [[i * 1000, i] for i in range(1000, 1022)], "each round, and one on each side"
    assert len(reads) < 100, "a part reads its own rows only"

    wide = api.bot_chart("long", "reward_per_step", "all", [10_000_000, 40_000_000])
    assert not wide["every"] and len(wide["detail"]) == 600
    assert all(abs(y - x / 1000) < 1 for x, y in wide["detail"]), "a stretch's means"
    assert len(api.bot_chart("long", "now_and_then", "all", [10_000_000, 40_000_000])["detail"]) > 100
    share = api.bot_chart("long", "share_goal", "all", [1_000_500, 1_020_000])
    assert {y for _, y in share["detail"]} == {25}, "a reward's share in percent"

    newest = api.bot_chart("long", "reward_per_step", "all", [59_990_500, None])
    assert newest["detail"][-1] == [60_000_000, 60_000]
    with folder.metrics.open("a", encoding="utf-8") as out:
        out.write("60001000,60001,100,60001,1,3,\n")
    newest = api.bot_chart("long", "reward_per_step", "all", [59_990_500, None])
    assert newest["detail"][-1] == [60_001_000, 60_001], "it keeps up"
    assert api.bot_chart("long", "no_such_chart")["points"] == []


def test_a_damaged_steps_cell_does_not_move_the_part(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    folder = make_bot(runs, "hurt")
    trained(folder, 2_000)
    lines = folder.metrics.read_text(encoding="utf-8").splitlines(keepends=True)
    for i in (1_000, 1_001):  # where the search looks first
        lines[i] = "??" + lines[i]
    folder.metrics.write_text("".join(lines), encoding="utf-8")
    part = Api(tmp_path, runs).bot_chart("hurt", "reward_per_step", "all", [100_500, 120_000])
    assert part["detail"] == [[i * 1000, i] for i in range(100, 122)]


def test_two_bots_line_up_by_their_agent_steps(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    trained(make_bot(runs, "one"), 2_000)
    trained(make_bot(runs, "two"), 5_000, each=700, first=100_000)
    never = make_bot(runs, "never")
    assert not never.metrics.exists()
    api = Api(tmp_path, runs)
    both = api.bot_chart("one", "reward_per_step", other="two")
    assert both["other"]["points"][-1][0] == 3_500_000, "all of the other's training"
    assert both["rewards"] == "same"
    part = api.bot_chart("one", "reward_per_step", "all", [100_000, 110_000], "two")
    for line, each in ((part["detail"], 1000), (part["other"]["detail"], 700)):
        assert line[0][0] <= 100_000 < line[1][0] and line[-2][0] <= 110_000 < line[-1][0], each
    # The last ten minutes are the shown bot's: the other's line is over the same steps.
    late = api.bot_chart("one", "reward_per_step", "minutes", other="two")
    steps = [x for x, _ in late["other"]["detail"]]
    assert late["points"][0][0] - 1400 < steps[0] and steps[-1] <= 2_000_000 + 1400
    late = api.bot_chart("one", "reward_per_step", "minutes", [1_990_000, None], other="two")
    assert late["other"]["detail"][-1][0] <= 2_000_000 + 1400

    assert api.bot_chart("one", "reward_per_step", other="never")["other"]["points"] == []
    assert api.bot_chart("one", "reward_per_step", other="nobody")["other"] == {
        "name": "nobody",
        "gone": True,
    }


def test_whether_two_bots_are_paid_alike(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    blocks = [
        '[[rewards]]\nname = "goal"\nweight = 10.0\n',
        '[[rewards]]\nname = "touch_ball"\nweight = 1.0\n',
    ]
    bare = re.split(r"(?m)^\[\[rewards\]\]", TINY)[0]
    trained(make_bot(runs, "one", bare + "\n".join(blocks)), 5)
    trained(make_bot(runs, "turned", bare + "\n".join(reversed(blocks))), 5)
    trained(make_bot(runs, "other", bare + "\n".join(blocks).replace("10.0", "20.0")), 5)
    broken = make_bot(runs, "broken", bare)
    trained(broken, 5)
    broken.settings.write_text("not a settings file", encoding="utf-8")
    api = Api(tmp_path, runs)
    said = {
        b: api.bot_chart("one", "reward_per_step", other=b)["rewards"] for b in ("turned", "other", "broken")
    }
    assert said == {"turned": "same", "other": "differ", "broken": "unknown"}


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_the_other_bots_line_differs_by_brightness_from_every_folders(theme: str) -> None:
    def colours(name: str) -> dict[str, str]:
        text = (app.WEB / name).read_text(encoding="utf-8")
        block = text.split(f':root[data-theme="{theme}"] {{')[1].split("}")[0]
        return dict(re.findall(r"--([\w-]+): (#[0-9A-Fa-f]{6})", block))

    lines, text = colours("31_overview.css"), colours("00_tokens.css")["text"]
    for k in range(1, 8):
        assert livery.contrast(text, lines[f"c{k}"]) >= 2.5, k
    assert livery.contrast(lines["c1"], lines["c0"]) >= 1.5


READ = "document.querySelector('#lc-key').textContent.replace(/\\s+/g, ' ')"
SHOWN = "largeShown()"
CARD = "[data-folder=yours] [data-chart-id=reward_per_step]"


# The numbers on the height scale of the large chart, drawn anew (from `held`, when given).
SCALE = """held => {
  const cv = document.getElementById("lc-canvas"), own = cv.__large, out = [];
  const pen = CanvasRenderingContext2D.prototype, draw = pen.fillText;
  pen.fillText = function (text, x, y) { if (x === 0) out.push(text); draw.call(this, text, x, y); };
  if (held) cv.__large = () => held;
  drawSeries(cv, chById(S.lc.id));
  cv.__large = own; pen.fillText = draw;
  return out;
}"""


def drag(tab: Any, start: float, end: float) -> None:
    """Drags over the large chart from one part of its width to another."""
    box = tab.locator("#lc-canvas").bounding_box()
    left = tab.evaluate("document.getElementById('lc-canvas').__gutter")
    x = [box["x"] + left + (box["width"] - left - 6) * at for at in (start, end)]
    tab.mouse.move(x[0], box["y"] + 60)
    tab.mouse.down()
    tab.mouse.move(x[1], box["y"] + 60, steps=4)
    tab.mouse.up()


def test_the_large_chart_opens_zooms_and_gives_the_keyboard_back(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    folder = make_bot(runs, "racer", saves=1)
    trained(folder, 20_000)
    entry = {"steps": 5_000_000, "at": 1.0, "changes": [{"key": "ppo.policy_lr", "from": 1, "to": 2}]}
    settings_history._append(folder.root / settings_history.FILE, [entry])
    api = Api(tmp_path, runs)
    asked: list[Any] = []
    real: Any = api.bot_chart

    def bot_chart(*args: Any) -> dict[str, Any]:
        asked.append(args[3])
        out: dict[str, Any] = real(*args)
        return out

    api.bot_chart = bot_chart  # type: ignore[method-assign]
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(
                browser, api, errors, viewport={"width": 900, "height": 640}, reduced_motion="reduce"
            )
            open_bot(tab, "racer")
            tab.wait_for_function("(chPoints('reward_per_step') || []).length")
            number = tab.text_content(f"{CARD} [data-last]")

            # With the mouse: the same title, number and explanation, inside the window.
            tab.click(f"{CARD} canvas")
            tab.wait_for_function("S.lc.data")
            assert tab.locator(".modal h2").text_content().endswith("All rewards together")
            assert tab.text_content("#lc-key b") == number
            assert tab.text_content(".lc-about") == tab.text_content(f"{CARD} .note")
            assert tab.evaluate("(m => m.scrollHeight <= m.clientHeight && m.scrollWidth <= m.clientWidth)"
                                "(document.querySelector('.modal'))"), "it fits a small window"  # fmt: skip
            box = tab.locator("#lc-canvas").bounding_box()
            at = tab.evaluate("document.getElementById('lc-canvas').__X(5e6)")
            tab.mouse.move(box["x"] + at, box["y"] + 50)
            assert re.search(r"at [45],\d{3},\d{3} steps", tab.evaluate(READ))
            assert "at 5.0M steps" in tab.text_content(".lc-plot [data-tip]"), "the settings change is marked"

            # A drag zooms in, with points of that part only; the mark stays; a double click zooms out.
            drag(tab, 0.2, 0.3)
            tab.wait_for_function("S.lc.zoom && S.lc.zoomed === largeKey()")
            assert asked[-1] == pytest.approx([4e6, 6e6], abs=1e5)
            assert tab.evaluate("largeHeld().raw.length") >= 500, "more than the 240 of the whole chart"
            cv = "document.getElementById('lc-canvas')"
            assert tab.evaluate(f"chChanges({cv}, {cv}.__x0, {cv}.__x1).length") == 1
            box = tab.locator("#lc-canvas").bounding_box()
            tab.mouse.dblclick(box["x"] + 300, box["y"] + 60)
            tab.wait_for_function("!S.lc.zoom && S.lc.zoomed === ''")
            assert tab.is_disabled("#lc-whole")

            # The newest part follows the training, an older one stays as it is.
            drag(tab, 0.9, 1.0)
            tab.wait_for_function("S.lc.zoom && S.lc.zoomed === largeKey()")
            with folder.metrics.open("a", encoding="utf-8") as out:
                out.write("20001000,20001,100,20001,1,3,\n")
            tab.evaluate("TAB_REFRESH.overview()")
            tab.wait_for_function(f"{SHOWN}[1] === 20001000")
            tab.click("#lc-whole")
            tab.wait_for_function("!S.lc.zoom && S.lc.zoomed === ''")
            tab.keyboard.press("+")
            tab.wait_for_function("S.lc.zoom", timeout=5000)  # the keys work on after the button
            tab.click(".lc-about")
            tab.keyboard.press("0")
            tab.wait_for_function("!S.lc.zoom && S.lc.zoomed === ''", timeout=5000)  # and beside the chart
            drag(tab, 0.2, 0.3)
            tab.wait_for_function("S.lc.zoom && S.lc.zoomed === largeKey()")
            count, shown = len(asked), tab.evaluate(SHOWN)
            tab.evaluate("TAB_REFRESH.overview()")
            assert (len(asked), tab.evaluate(SHOWN)) == (count, shown)
            tab.click("[data-seg=lcspan] [data-v=minutes]")
            tab.wait_for_function("S.lc.data.span === 'minutes' && !S.lc.zoom")
            assert tab.evaluate(SHOWN)[0] > 19_000_000
            tab.click("[data-seg=lcsmooth] [data-v='1']")
            assert tab.text_content("#lc-key b") == tab.evaluate(
                "(l => chValue(l[l.length - 1][1], ''))(chLine(S.lc.data.points))"
            )
            tab.click("[data-seg=lcsmooth] [data-v='0']")
            tab.keyboard.press("Escape")
            assert tab.locator("#lc-canvas").count() == 0

            # With the keyboard.
            tab.focus(f"{CARD} canvas")
            tab.keyboard.press("Enter")
            tab.wait_for_function("S.lc.data")
            assert tab.evaluate("document.activeElement.id") == "lc-canvas"
            tab.keyboard.press("ArrowLeft")
            first = tab.evaluate("S.chHover.step")
            tab.keyboard.press("ArrowLeft")
            assert tab.evaluate("S.chHover.step") < first, "the arrows read the points"
            tab.keyboard.press("Home")
            tab.keyboard.press("0")
            whole = tab.evaluate(SHOWN)
            tab.evaluate("chUnmark()")
            tab.keyboard.press("+")
            half = tab.evaluate(SHOWN)
            assert half[1] - half[0] == pytest.approx((whole[1] - whole[0]) / 2, rel=0.01)
            tab.keyboard.press("ArrowRight")
            moved = tab.evaluate(SHOWN)
            assert moved[0] > half[0] and moved[1] - moved[0] == pytest.approx(half[1] - half[0], rel=0.01)
            for _ in range(20):
                tab.wait_for_function("S.lc.zoomed === largeKey()")
                tab.keyboard.press("+")
            tab.wait_for_function("S.lc.zoomed === largeKey()")
            close = tab.evaluate(SHOWN)
            assert 3000 <= close[1] - close[0] <= 9000, "a few rounds is as close as it goes"
            tab.keyboard.press("-")
            assert tab.evaluate(SHOWN)[0] < close[0]
            tab.keyboard.press("0")
            assert tab.evaluate(SHOWN) == whole
            tab.keyboard.press("Escape")
            assert tab.locator("#modal .modal").count() == 0
            assert tab.evaluate("document.activeElement.id") == "ch-cv-yours-reward_per_step"

            # From the chart's menu.
            tab.click(f"{CARD} [data-chmenu]")
            tab.click(".ch-menu [data-chlarge]")
            tab.wait_for_selector("#lc-canvas")
            tab.keyboard.press("Escape")
            assert tab.evaluate("document.activeElement.id") == "ch-menu-yours-reward_per_step"
        finally:
            browser.close()
    assert errors == []


def test_comparing_two_bots_in_the_large_chart(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    trained(make_bot(runs, "racer", saves=1), 2_000)
    trained(
        make_bot(runs, "rival", TINY.rstrip() + '\n\n[[rewards]]\nname = "demo"\nweight = 3.0\n', 1), 1_000
    )
    for k in range(9):
        make_bot(runs, f"spare-{k}")
    entry = {"steps": 500_000, "at": 1.0, "changes": [{"key": "ppo.policy_lr", "from": 1, "to": 2}]}
    settings_history._append(runs / "racer" / settings_history.FILE, [entry])
    api = Api(tmp_path, runs)
    assert api.bot_chart("racer", "reward_per_step", other="rival")["rewards"] == "differ"
    errors: list[str] = []
    notes = "#lc-notes"
    differ = "paid by different rewards"
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors, viewport={"width": 1366, "height": 768})
            open_bot(tab, "racer")
            tab.wait_for_function("(chPoints('reward_per_step') || []).length")
            prefs = api.home()["prefs"]
            tab.click(f"{CARD} canvas")
            tab.wait_for_function("S.lc.data")
            assert "Ladder" not in tab.text_content(notes)

            # Picked from the list, searched; Escape closes the list only.
            tab.click("#lc-pick")
            assert tab.locator(".lc-list [data-lcwith]").count() == 10, "every other bot"
            tab.keyboard.press("Escape")
            assert tab.locator(".lc-list").count() == 0 and tab.locator("#lc-canvas").count() == 1
            tab.click("#lc-pick")
            tab.keyboard.type("riv")
            assert tab.locator(".lc-list [data-lcwith]").count() == 1
            tab.click(".lc-list [data-lcwith=rival]")
            tab.wait_for_function("largeOther()")
            assert tab.locator(".lc-name").count() == 2
            assert "Upright dashed line: a settings change" in tab.text_content(notes), "not the other bot's"
            assert differ in tab.text_content(notes) and "Tools, Ladder" in tab.text_content(notes)

            # Both numbers at the point under the mouse; none past the other's training.
            box = tab.locator("#lc-canvas").bounding_box()
            tab.mouse.move(box["x"] + box["width"] * 0.3, box["y"] + 60)
            said = tab.eval_on_selector_all(
                ".lc-name b", "els => els.map(e => Number(e.textContent.replace(/,/g, '')))"
            )
            assert said[0] == pytest.approx(said[1], abs=10), "the same steps, the same climb"
            tab.mouse.move(box["x"] + box["width"] * 0.9, box["y"] + 60)
            assert tab.text_content(".lc-name.theirs b") == "not trained here"
            drag(tab, 0.8, 0.9)
            tab.wait_for_function("S.lc.zoom && S.lc.zoomed === largeKey()")
            assert "rival has no numbers in this part" in tab.text_content(notes)
            scale = tab.evaluate(SCALE)
            assert min(float(v.replace("k", "")) for v in scale) > 1.5, "made for racer's line alone"
            part = {"raw": [[1, 1], [2, 2]], "from": 0, "to": 3}
            for theirs, highest in (([[-9, 800], [-1, 900]], "2"), ([[-1, 900], [4, 900]], "800")):
                assert tab.evaluate(SCALE, part | {"other": theirs})[-1] == highest, "a line crossing counts"
            assert tab.evaluate("chTicks(-0.05, 1.05, 4, '%')[0][1]") == "0%"

            # A refresh leaves the open list where it is, also when another bot trained on.
            tab.click("#lc-pick")
            tab.focus(".lc-list [data-lcwith=spare-8]")
            tab.evaluate("document.querySelector('.lc-bots').scrollTop = 60")
            place = "[document.activeElement.dataset.lcwith, document.querySelector('.lc-bots').scrollTop]"
            before = tab.evaluate(place)
            assert before[0] == "spare-8" and before[1] > 0
            trained(RunFolder(runs / "spare-0"), 3)
            tab.evaluate("loadHome().then(() => TAB_REFRESH.overview())")
            tab.wait_for_function("homeBot('spare-0').agent_steps === 3000")
            tab.evaluate("loadLarge()")
            assert tab.evaluate(place) == before
            tab.keyboard.press("Escape")
            assert tab.locator(".lc-list").count() == 0 and tab.locator("#lc-canvas").count() == 1

            # From beside the chart, Shift+Tab stays in the window.
            tab.click(".lc-about")
            tab.keyboard.press("Shift+Tab")
            assert tab.evaluate("document.activeElement.matches('.modal .foot [data-close]')")
            tab.keyboard.press("Escape")

            # Remembered for the next chart, not on disk; a chart no reward pays into says nothing of them.
            tab.click("[data-folder=yours] [data-chart-id=steps_per_second] canvas")
            tab.wait_for_function("S.lc.data && largeOther()")
            assert differ not in tab.text_content(notes)
            assert api.home()["prefs"] == prefs
            tab.click("#lc-pick")
            tab.click(".lc-list [data-lcwith=spare-3]")
            tab.wait_for_function("largeOther()")
            assert "spare-3 has no numbers for this chart." in tab.text_content(notes)
            tab.click("#lc-pick")
            tab.click(".lc-list [data-lcwith=rival]")
            tab.wait_for_function("largeOther()")

            # Deleted while it is compared.
            shutil.rmtree(runs / "rival")
            tab.evaluate("TAB_REFRESH.overview()")
            tab.wait_for_function("!largeWith()")
            assert "There is no bot called rival any more" in tab.text_content(notes)
            assert tab.locator(".lc-name").count() == 1
            tab.click("#lc-pick")
            tab.click(".lc-list [data-lcwith=spare-3]")
            tab.click("#lc-alone")
            assert tab.locator("#lc-alone").count() == 0 and tab.text_content("#lc-pick") == "Compare with…"

            # The bot on show deleted: its window closes with its page.
            shutil.rmtree(runs / "racer")
            tab.evaluate("loadHome().then(refreshBot).then(refreshBot)")
            tab.wait_for_function("S.view === 'home'")
            assert tab.locator("#lc-canvas").count() == 0
            tab.keyboard.press("0")
        finally:
            browser.close()
    assert errors == []
