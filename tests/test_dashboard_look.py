"""The dashboard's look and shell: the colours' contrast, each bot's emblem and colours, the top
band with the brand's logo and credit, the Open RLBot help and the Check this PC page."""

from __future__ import annotations

import colorsys
import itertools
import json
import re
from pathlib import Path
from typing import Any

import pytest

from browser import open_bot, open_chromium, playwright_or_skip
from nitro import brand
from nitro.cli import main
from nitro.dashboard import app, checks, livery
from nitro.dashboard.api import Api
from test_dashboard import ROOT, make_bot

TOKENS = app.WEB / "00_tokens.css"
# The two teams' colours in the dark and the light theme: no bot's livery may be taken for a team.
TEAM_COLOURS = ("#5B97FF", "#1B58D6", "#FF8A2B", "#C24E00")
DOCTOR_JSON = {
    "version": "1.0.0",
    "verdict": "1 problem must be fixed before training.",
    "checks": [
        {"name": "Python", "status": "OK", "detail": "3.11.9", "fix": ""},
        {"name": "GPU", "status": "WARN", "detail": "PyTorch cannot see an NVIDIA GPU", "fix": "Update it."},
        {"name": "Collision meshes", "status": "FAIL", "detail": "not found", "fix": "Copy them."},
    ],
}


def themes() -> dict[str, dict[str, str]]:
    """The colours of each theme in 00_tokens.css, by name: the light theme changes some of the dark one's."""
    text = TOKENS.read_text(encoding="utf-8")

    def colours(opening: str) -> dict[str, str]:
        return dict(re.findall(r"--([\w-]+):\s*(#[0-9A-Fa-f]{6})", text.split(opening)[1].split("}")[0]))

    dark = {**colours("\n:root {"), **colours(':root[data-theme="dark"] {')}
    return {"dark": dark, "light": {**dark, **colours(':root[data-theme="light"] {')}}


def hue(colour: str) -> tuple[float, float]:
    """A colour's hue in degrees and its saturation (0 to 1)."""
    r, g, b = (int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5))
    h, _, s = colorsys.rgb_to_hls(r, g, b)
    return h * 360, s


def opened(browser: Any, api: Api, errors: list[str], **page_options: Any) -> Any:
    """The dashboard's page in a new tab, talking to `api`."""
    tab = browser.new_page(**page_options)
    tab.on("pageerror", lambda e: errors.append(str(e)))
    tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
    tab.add_init_script("window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});")
    tab.goto("about:blank")
    tab.set_content(app.page(api))
    return tab


def test_text_reads_on_every_surface_in_both_themes() -> None:
    pairs = [
        *(("text", surface) for surface in ("bg", "panel", "raised", "block")),
        *(("dim", surface) for surface in ("bg", "panel", "raised", "block")),
        *(("good-text", surface) for surface in ("bg", "panel", "raised")),
        *(("bad-text", surface) for surface in ("bg", "panel", "raised")),
        *(("link", surface) for surface in ("bg", "panel", "raised")),
        ("on-yellow", "yellow"),
        ("on-strong", "strong"),
        ("on-good", "good"),
        ("on-bad", "bad"),
        ("band-text", "band"),
        ("band-dim", "band"),
        ("band-text", "band-raised"),
        ("yellow", "band"),
        ("yellow", "board"),
        ("band-text", "board"),
    ]
    for theme, colours in themes().items():
        assert colours["yellow"] == "#FF6329" and colours["on-yellow"] == "#100E0C", "one orange in both"
        for text, surface in pairs:
            ratio = livery.contrast(colours[text], colours[surface])
            assert ratio >= 4.5, f"{theme}: --{text} on --{surface} is only {ratio:.2f} to 1"
        for series in ("blue", "orange", "good"):  # chart lines, on the page and on panels
            for surface in ("bg", "panel"):
                assert livery.contrast(colours[series], colours[surface]) >= 3, (theme, series, surface)
        assert livery.contrast(colours["field-rule"], colours["panel"]) >= 3, "a field's edge shows"


def test_the_automatic_colours_are_no_teams_and_each_easy_to_tell_apart() -> None:
    assert len(livery.COLOURS) == 7 and {b for _, b in livery.PALETTE} == {livery.WHITE}
    for colour in livery.COLOURS:
        assert livery.contrast(colour, "#171C22") >= 3.2, "it shows on the dark page"
        assert livery.checked(livery.marks()[0], colour, livery.WHITE)["main"] == colour, "it can be chosen"
        degrees, saturation = hue(colour)
        for team in TEAM_COLOURS:
            away = abs((degrees - hue(team)[0] + 180) % 360 - 180)
            assert saturation < 0.15 or away >= 15, f"{colour} looks like a team's"
    for one, other in itertools.combinations(livery.COLOURS, 2):
        channels = zip(*(tuple(int(c[i : i + 2], 16) for i in (1, 3, 5)) for c in (one, other)), strict=True)
        assert sum((a - b) ** 2 for a, b in channels) ** 0.5 > 60, f"{one} and {other} are too alike"


def test_an_emblem_is_kept_with_the_bot_once_chosen_and_checked_first(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    folder = make_bot(runs, "painted")
    api = Api(ROOT, runs)
    automatic = api.home()["bots"][0]["livery"]
    assert automatic == api.bot("painted")["livery"] and automatic["chosen"] is False
    assert not (folder.root / livery.FILE).exists(), "the owner chose nothing yet"
    mark = livery.marks()[5]
    changed = api.set_livery("painted", mark, "#0f6b3e", "#FFD60A")
    number = livery.number("painted")
    assert changed == {
        "livery": {
            "mark": mark,
            "main": "#0F6B3E",
            "contrast": "#FFD60A",
            "flip": False,
            "chosen": True,
            "number": number,
        }
    }
    assert json.loads((folder.root / livery.FILE).read_text(encoding="utf-8")) == {
        "number": number,
        "main": "#0F6B3E",
        "contrast": "#FFD60A",
        "mark": mark,
    }
    assert Api(ROOT, runs).home()["bots"][0]["livery"] == changed["livery"], (
        "kept when the window opens again"
    )
    for wrong, main_colour, second, said in (
        ("race-car", "#0F6B3E", "#FFD60A", "pick one from the list"),
        (7, "#0F6B3E", "#FFD60A", "pick one from the list"),
        (["wolf"], "#0F6B3E", "#FFD60A", "pick one from the list"),
        (mark, "green", "#FFD60A", "main colour"),
        (mark, "#0F6B3E", "#FFD60", "second colour"),
        (mark, "#0F6B3E", None, "second colour"),
        (mark, "#0F6B3E", "#0F6B3F", "too alike"),
    ):
        assert said in api.set_livery("painted", wrong, main_colour, second)["error"]
        assert said in api.check_livery(wrong, main_colour, second)["error"]
    assert "no bot called ghost" in api.set_livery("ghost", mark, "#0F6B3E", "#FFD60A")["error"]
    assert api.bot("painted")["livery"] == changed["livery"], "a refused change changes nothing"
    (folder.root / livery.FILE).write_text('{"number": "7", "main": 5}', encoding="utf-8")
    assert api.bot("painted")["livery"] == {**automatic, "number": "07"}, "a broken file: the automatic one"


def test_check_this_pc_reads_what_nitro_doctor_prints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shown = checks.read("a warning line first\n" + json.dumps(DOCTOR_JSON) + "\n")
    assert [(c["name"], c["state"]) for c in shown["checks"]] == [
        ("Python", "ok"),
        ("GPU", "warning"),
        ("Collision meshes", "problem"),
    ]
    assert shown["checks"][2] == {
        "name": "Collision meshes",
        "state": "problem",
        "message": "not found",
        "fix": "Copy them.",
        "details": "",
        "actions": [],
    }
    assert (shown["problems"], shown["warnings"], shown["command"]) == (1, 1, "nitro doctor")
    assert shown["verdict"] == "1 problem must be fixed before training."
    for printed in ("", "Traceback (most recent call last):\n  boom", '{"checks": [{"name": "x"}]}'):
        assert "stopped before they were done" in checks.read(printed, "it broke")["error"]
        assert checks.read(printed, "it broke")["actions"][0]["do"] == "repair"
    assert "it broke" in checks.read("", "it broke")["details"]

    main(["doctor", "--json"])  # exit code 1 only with a failed check: here it is the output that counts
    report = json.loads(capsys.readouterr().out)
    names = {check["name"] for check in report["checks"]}
    assert {"Python", "Graphics card", "Rust core", "Disk space"} <= names
    assert all(check["status"] in ("OK", "WARN", "FAIL") for check in report["checks"]) and report["verdict"]

    real = Api(ROOT, tmp_path / "runs").check_pc()  # the command itself, as its own process
    assert "error" not in real, real
    shown = [check["name"] for check in real["checks"]]
    assert shown[: len(report["checks"])] == [check["name"] for check in report["checks"]]
    assert all(check["state"] in ("ok", "note", "warning", "problem") for check in real["checks"])
    assert all(check["fix"] for check in real["checks"] if check["state"] != "ok"), "each one says how to fix"


def test_the_page_is_one_text_with_the_brand_inside() -> None:
    source = app.page_source()
    assert app.TITLE == "NitroLearn by Raze" and f"<title>{app.TITLE}</title>" in source
    assert source.count(brand.logo()) == 1 and "<!--" not in source.split("<body>")[1], "every mark filled"
    assert f'<span class="by">{brand.CREDIT}</span>' in source
    assert (
        "For offline training and RLBot matches only. Never use a bot online against real players." in source
    )
    assert f"{brand.NAME} {brand.CREDIT} · free for non-commercial use" in source
    page = source.replace("/*FONTS*/", brand.font_faces("Archivo"))
    fetched = re.findall(
        r"""(?:src|href)\s*=\s*["']?(?:https?:)?//|url\(\s*["']?(?:https?:)?//|@import""", page
    )
    assert fetched == [], "the page fetches nothing: no network, no files beside it"
    late = Api(ROOT, ROOT / "runs").late_fonts()["css"]
    assert late.count("@font-face") == 2 and "JetBrains Mono" in late, "follows once the page stands"
    assert late + "\n" not in page and brand.font_faces("Archivo") + "\n" + late == brand.font_faces()
    style = app.style()
    assert "/*" not in style, "the style's comments take no room in the page"
    assert not re.search(r"border-radius:\s*[1-9]", style), "square corners"
    assert not re.search(r"(?:text-shadow|backdrop-filter|filter:\s*(?:blur|drop-shadow))", style), (
        "no glow or glass"
    )
    for shadow in re.findall(r"box-shadow:\s*([^;}]+)", style):
        assert re.fullmatch(r"0 0 0 \d+px #[0-9A-Fa-f]{6}", shadow.strip()), f"a drop shadow: {shadow}"


def test_the_band_the_emblems_and_the_theme_switch_in_the_page(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    make_bot(runs, "shown", saves=1)
    make_bot(runs, "other")
    api = Api(ROOT, runs)
    api.set_livery("shown", livery.marks()[7], "#0F6B3E", "#FFD60A")
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors, viewport={"width": 1440, "height": 920})
            assert tab.title() == "NitroLearn by Raze"
            assert (
                tab.locator("#band .lockup svg").count() == 1 and tab.text_content("#band .by") == "by Raze"
            )
            assert tab.locator("#band .nav button").all_text_contents() == [
                *("Bots", "Ladder", "Resources", "Check this PC", "App settings", "Help"),
            ]
            assert tab.get_attribute("#band .nav [data-go=home]", "aria-current") == "page"
            # Help and ideas: support, bug reports and ideas on the NitroLearn Discord server, said plainly.
            tab.click("#band .nav [data-go=help]")
            tab.wait_for_selector("text=Join the NitroLearn Discord server")
            helps = tab.text_content("#main")
            reasons = ("NitroLearn Discord server", "Get help", "Report a bug", "Suggest an idea")
            assert all(w in helps for w in reasons)
            assert "https://discord.gg/MNGn6vKPMC" in helps
            tab.click("#band .nav [data-go=home]")
            tab.wait_for_selector(".botcard[data-bot=shown]")
            assert "Never use a bot online against real players" in tab.text_content("#foot")
            band = tab.evaluate("getComputedStyle(document.querySelector('#band')).backgroundColor")
            # Each row shows its bot's own emblem: its two parts, in the bot's two colours.
            drawn = """name => [...document.querySelectorAll(`.botcard[data-bot=${name}] svg.emblem path`)]
                .map(part => [part.getAttribute("d"), getComputedStyle(part).fill])"""
            marks = {m["key"]: m for m in json.loads(livery.MARKS.read_text(encoding="utf-8"))}
            chosen = marks[livery.marks()[7]]
            assert tab.evaluate(drawn, "shown") == [
                [chosen["a"], "rgb(44, 125, 85)"],  # its dark green, lightened as far as the page needs
                [chosen["b"], "rgb(255, 214, 10)"],
            ]
            other = livery.read(runs / "other")
            colours = [livery.WHITE, other["main"]] if other["flip"] else [other["main"], livery.WHITE]
            assert tab.evaluate(drawn, "other") == [
                [marks[other["mark"]][part], "rgb({}, {}, {})".format(*bytes.fromhex(colour[1:]))]
                for part, colour in zip("ab", colours, strict=True)
            ]
            assert other["mark"] != chosen["key"], "two bots, two emblems"
            plain = tab.evaluate("emblem({}, 40)")
            assert plain.count("--size:40px") == 1 and plain.count("<path") == 2, (
                "a bot without one still draws"
            )

            open_bot(tab, "shown")
            tab.wait_for_selector(f"#bothead #bh-emblem .arena[data-mark={chosen['key']}] .arena-paint")
            assert tab.text_content("#bothead .crumbs") == "Bots / shown"
            assert tab.get_attribute("#band .nav [data-go=home]", "aria-current") == "page", (
                "still the Bots page"
            )
            tab.click("#bothead .crumbs [data-go=home]")
            tab.wait_for_selector(".botcard[data-bot=shown]")

            assert tab.get_attribute("html", "data-theme") == "dark"
            tab.click("#theme-switch")
            tab.wait_for_function("document.documentElement.dataset.theme === 'light'")
            assert api.home()["prefs"]["theme"] == "light", "remembered"
            assert tab.evaluate("getComputedStyle(document.body).backgroundColor") == "rgb(238, 240, 242)"
            assert tab.evaluate("getComputedStyle(document.querySelector('#band')).backgroundColor") != (
                "rgb(238, 240, 242)"
            ), "the band stays black"
            assert band == "rgb(8, 10, 13)"
            assert [fill for _, fill in tab.evaluate(drawn, "shown")] == [
                "rgb(15, 107, 62)",
                "rgb(156, 131, 6)",
            ], "on the light page its green as chosen, its yellow darker"
            tab.click("#band .nav [data-go=prefs]")
            tab.click("[data-seg=theme] [data-v=dark]")
            tab.wait_for_function("document.documentElement.dataset.theme === 'dark'")
            assert tab.get_attribute("#band .nav [data-go=prefs]", "aria-current") == "page"

            rounded = tab.evaluate(
                "[...document.querySelectorAll('*')].filter(el => { const s = getComputedStyle(el); "
                "return parseFloat(s.borderTopLeftRadius) > 0 || s.boxShadow !== 'none'; }).length"
            )
            assert rounded == 0, "no rounded corner and no shadow on the page"
            tab.set_viewport_size({"width": 900, "height": 640})
            assert tab.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), (
                "the band wraps at the smallest window, nothing runs off the side"
            )
            reopened = opened(browser, api, errors)
            assert reopened.get_attribute("html", "data-theme") == "dark", "the stored look opens"
        finally:
            browser.close()
    assert errors == []


def test_open_rlbot_explains_itself_until_rlbot_is_chosen(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    make_bot(runs, "shown")
    api = Api(ROOT, runs)
    program = tmp_path / "RLBot.exe"
    program.write_bytes(b"")
    asked: list[str] = []
    started: list[str] = []

    def choose() -> dict[str, Any]:  # in place of the window's file dialog and of starting the program
        asked.append("where")
        api.set_pref("rlbot_program", str(program))
        return {"opened": str(program)}

    def start() -> dict[str, Any]:
        chosen = api.home()["prefs"].get("rlbot_program", "")
        if not chosen:
            return {"need_program": True}
        started.append(chosen)
        return {"opened": chosen}

    api.choose_rlbot = choose  # type: ignore[method-assign]
    api.open_rlbot = start  # type: ignore[method-assign]
    assert Api(ROOT, runs).open_rlbot() == {"need_program": True}, "nothing chosen yet: it asks"
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            tab.click("#band [data-go=rlbot]")
            tab.wait_for_selector(".modal >> text=Open RLBot")
            said = tab.text_content(".modal")
            assert "real Rocket League match" in said and "offline" in said, "what RLBot is for"
            assert "where RLBot's program is" in said and "rlbot.org" in said
            assert tab.locator(".modal a").count() == 0, (
                "its site is text, not a link the window would follow"
            )
            tab.click(".modal [data-close]")
            assert asked == [] and not tab.is_visible(".modal")
            tab.click("#band [data-go=rlbot]")
            tab.click(".modal [data-act=rlbot-choose-close]")
            tab.wait_for_selector(".toast >> text=RLBot is remembered")
            assert asked == ["where"] and not tab.is_visible(".modal")
            tab.click("#band [data-go=rlbot]")
            tab.wait_for_selector(".toast >> text=Opening RLBot")
            assert started == [str(program)] and not tab.is_visible(".modal"), "chosen: it just opens"
            tab.click("#band .nav [data-go=prefs]")
            tab.wait_for_selector(f"#main >> text={program.name}")
        finally:
            browser.close()
    assert errors == []


def test_the_check_this_pc_page_lists_each_check_with_its_fix(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    make_bot(runs, "shown")
    api = Api(ROOT, runs)
    runs_of_it: list[int] = []

    def check() -> dict[str, Any]:
        runs_of_it.append(1)
        report = dict(DOCTOR_JSON)
        if len(runs_of_it) > 1:  # fixed by the second look
            report["checks"] = [{**c, "status": "OK", "fix": ""} for c in DOCTOR_JSON["checks"]]  # type: ignore[union-attr]
            report["verdict"] = "All required checks passed."
        return checks.read(json.dumps(report))

    api.check_pc = check  # type: ignore[method-assign]
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            tab.click("#band .nav [data-go=doctor]")
            tab.wait_for_selector(".check-row >> nth=2")
            assert tab.get_attribute("#band .nav [data-go=doctor]", "aria-current") == "page"
            rows = tab.locator(".check-row")
            assert [rows.nth(i).get_attribute("data-state") for i in range(3)] == [
                "problem",
                "warning",
                "ok",
            ], "what needs someone comes first"
            assert [rows.nth(i).locator(".tag").text_content() for i in range(3)] == [
                "Problem",
                "Warning",
                "OK",
            ]
            assert "Arena files" in rows.nth(0).text_content() and "not found" in rows.nth(0).text_content()
            assert "Copy them." in rows.nth(0).locator(".fix").text_content()
            assert rows.nth(2).locator(".fix").count() == 0, "nothing to fix where all is well"
            assert "1 problem must be fixed before training." in tab.text_content("#main .banner.bad")
            assert "nitro doctor" not in tab.text_content("#main")
            tab.click("[data-act=doctor-run]")
            tab.wait_for_selector("#main .banner >> text=All required checks passed.")
            assert tab.locator(".check-row[data-state=ok]").count() == 3 and len(runs_of_it) == 2
            tab.click("#band .nav [data-go=home]")
            tab.click("#band .nav [data-go=doctor]")
            tab.wait_for_selector(".check-row >> nth=2")
            assert len(runs_of_it) == 2, "coming back shows the last look; the button looks again"
        finally:
            browser.close()
    assert errors == []


def test_no_two_parts_of_the_page_declare_the_same_name() -> None:
    """The parts are joined into one script: a function or constant declared twice at the top level would
    silently replace the other part's."""
    import re
    from collections import defaultdict

    from nitro.dashboard import app

    declared: defaultdict[str, list[str]] = defaultdict(list)
    for part in sorted((app.WEB).glob("[0-9][0-9]_*.js")):
        for line in part.read_text(encoding="utf-8").splitlines():
            found = re.match(
                r"(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)|(?:const|let|var)\s+([A-Za-z_$][\w$]*)",
                line,
            )
            if found:
                declared[found.group(1) or found.group(2)].append(part.name)
    twice = {name: parts for name, parts in declared.items() if len(parts) > 1}
    assert twice == {}


def test_the_band_is_one_line_at_every_width(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    api = Api(ROOT, tmp_path / "runs")
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors, viewport={"width": 1440, "height": 640})
            tab.wait_for_selector("#theme-switch svg")
            one = tab.evaluate("document.querySelector('#band').offsetHeight")
            assert one < 70
            for width in range(1440, 839, -10):  # a 1280 px screen at 150% is 853
                tab.set_viewport_size({"width": width, "height": 640})
                tall, over = tab.evaluate(
                    "[document.querySelector('#band').offsetHeight,"
                    " document.documentElement.scrollWidth - window.innerWidth]"
                )
                assert tall == one and over <= 0, f"{width} px wide"
        finally:
            browser.close()
    assert errors == []


def test_the_keyboard_is_never_lost_or_hidden(tmp_path: Path) -> None:
    """Closing a dialog gives the keyboard back, a dialog says its name, the arrow keys walk a menu, and no
    field reached with Tab lies under the band or the bar of waiting changes."""
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    racer = make_bot(runs, "racer")
    rows = "".join(f"{n},{n},5,0.1\n" for n in range(1, 9))
    racer.metrics.write_text(
        "agent_steps,iteration,steps_per_second,reward_per_step\n" + rows, encoding="utf-8"
    )
    api = Api(ROOT, runs)
    api.stage("racer", "ppo.policy_lr", "0.0002")
    errors: list[str] = []
    focused = "(() => { const a = document.activeElement; return a.id || a.dataset.act || a.localName; })()"
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors, viewport={"width": 1440, "height": 700})
            open_bot(tab, "racer")
            tab.focus("[data-act=discard]")
            tab.keyboard.press("Enter")
            tab.wait_for_selector(".modal")
            named = tab.get_attribute(".modal", "aria-labelledby")
            assert tab.text_content(f"#{named}").startswith("Discard 1 change")
            tab.keyboard.press("Escape")
            assert tab.evaluate(focused) == "discard"

            tab.click("[data-tab=rewards]")
            tab.wait_for_selector("#rw-list .reward")
            hidden = """() => {
                  const a = document.activeElement, r = a.getBoundingClientRect();
                  if (a.closest("#band, #pending") || !r.height) return "";
                  const top = document.querySelector("#band").getBoundingClientRect().bottom;
                  const foot = document.querySelector("#pending").getBoundingClientRect().top;
                  return r.bottom <= top || r.top >= foot ? a.outerHTML.slice(0, 120) : "";
                }"""
            for key in ("Tab", "Shift+Tab"):
                for _ in range(45):
                    tab.keyboard.press(key)
                    assert tab.evaluate(hidden) == "", key

            tab.click("#rw-tools")
            tab.wait_for_selector("#rw-tools-menu")
            items = tab.locator("#rw-tools-menu [role=menuitem]:not([disabled])").all_text_contents()
            at = "document.activeElement.textContent"
            assert len(items) > 1 and tab.evaluate(at) == items[0]
            for key, name in (
                ("ArrowDown", items[1]),
                ("End", items[-1]),
                ("ArrowDown", items[0]),
                ("ArrowUp", items[-1]),
                ("Home", items[0]),
            ):
                tab.keyboard.press(key)
                assert tab.evaluate(at) == name, key

            # A dialog from a menu's item, which is gone by then, gives it back to the menu's button.
            back = "document.activeElement.getAttribute('aria-haspopup') + document.activeElement.id"
            button = "rw-tools"
            tab.keyboard.press("End")
            assert tab.evaluate(at).startswith("New folder")
            tab.keyboard.press("Enter")
            tab.wait_for_selector(".modal")
            tab.keyboard.press("Escape")
            assert tab.evaluate(back) == f"menu{button}"
            tab.click("[data-tab=overview]")
            tab.focus("[data-chmenu] >> nth=0")
            button = tab.evaluate("document.activeElement.id")
            tab.keyboard.press("Enter")
            tab.wait_for_selector(".ch-menu")
            tab.keyboard.press("End")
            tab.keyboard.press("Enter")
            tab.wait_for_selector(".modal")
            tab.keyboard.press("Escape")
            assert tab.evaluate(back) == f"menu{button}"
        finally:
            browser.close()
    assert errors == []


def test_the_page_stays_put_while_a_bars_controls_are_used(tmp_path: Path) -> None:
    """The search box in the band and the wizard's row of buttons are always on screen: using them never
    scrolls the page behind them."""
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    make_bot(runs, "racer")
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, Api(ROOT, runs), errors, viewport={"width": 1440, "height": 700})

            def scrolled(to: int) -> None:
                tab.evaluate("y => scrollTo(0, y)", to)
                assert tab.evaluate("scrollY") == to

            def settled() -> int:
                tab.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
                return int(tab.evaluate("scrollY"))

            open_bot(tab, "racer")
            tab.click("[data-tab=rewards]")
            tab.wait_for_selector("#rw-list .reward")
            scrolled(600)
            tab.click("#finder-q")
            assert settled() == 600
            for key in ("s", "p", "e", "ArrowDown"):
                tab.keyboard.press(key)
                assert settled() == 600, key
            tab.keyboard.press("Escape")

            tab.click(".nav [data-go=home]")
            tab.click("#g-new")
            tab.wait_for_selector(".wiz-nav button")
            scrolled(100)
            for i in range(tab.locator(".wiz-nav button:not([disabled])").count()):
                tab.focus(f".wiz-nav button:not([disabled]) >> nth={i}")
                assert settled() == 100
        finally:
            browser.close()
    assert errors == []


def test_an_error_reads_as_a_sentence_and_the_page_is_no_live_region(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    make_bot(runs, "never-started")
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, Api(ROOT, runs), errors)
            for raw, shown in (
                ("it is not running", "It is not running."),
                ("never-started is not training", "never-started is not training."),
                ("runs/x/notes.json is broken", "runs/x/notes.json is broken."),
                ("Close it, then try again.", "Close it, then try again."),
            ):
                tab.evaluate("text => { toast(text, true); toast(text, true); }", raw)
                assert tab.locator(".toast").last.text_content() == shown
            assert tab.locator(".toast").count() == 4, "the same error twice shows once"
            assert tab.locator("#main").get_attribute("aria-live") is None
        finally:
            browser.close()
    assert errors == []


def test_a_contrast_theme_shows_what_is_on_and_chosen(tmp_path: Path) -> None:
    """Windows' contrast themes drop every background (forced colours)."""
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    make_bot(runs, "racer")
    errors: list[str] = []
    look = (
        "el => { const s = getComputedStyle(el);"
        " return [s.borderBottomColor, s.outlineStyle, s.backgroundColor]; }"
    )
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, Api(ROOT, runs), errors, forced_colors="active")
            open_bot(tab, "racer")
            tab.click("[data-tab=rewards]")
            tab.wait_for_selector("#rw-list .sw")
            assert tab.eval_on_selector("#rw-list .sw", "el => getComputedStyle(el).borderTopWidth") == "1px"
            tab.click("#rw-list .sw >> nth=0")
            on, off = (
                tab.eval_on_selector(f"#rw-list .sw{state}", look) for state in (":checked", ":not(:checked)")
            )
            assert on[2] != off[2], "on and off differ"
            chosen = tab.eval_on_selector(".tabs [aria-selected=true]", look)
            other = tab.eval_on_selector(".tabs [aria-selected=false]", look)
            assert chosen[0] != other[0]
            tab.click("[data-tab=overview]")
            tab.click(".nav [data-go=prefs]")
            seg = "[data-seg=theme]"  # the Look choice: the page left behind has other ones
            tab.wait_for_selector(seg)
            picked = tab.eval_on_selector(f"{seg} [aria-pressed=true]", look)
            assert picked[1] == "solid" != tab.eval_on_selector(f"{seg} [aria-pressed=false]", look)[1]
        finally:
            browser.close()
    assert errors == []


def test_switched_off_and_unmatched_rows_keep_readable_text() -> None:
    """Faded text falls under 4.5 to 1: these rows use the dim colour, which does not."""
    style = app.style()
    for rule in (".reward.off .title", ".set-group.none"):
        body = style.split(rule + " {")[1].split("}")[0]
        assert "var(--dim)" in body and "opacity" not in body
    assert ".reward.off .about" not in style
