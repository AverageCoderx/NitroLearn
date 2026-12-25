"""`nitro dashboard`: the dashboard in its own window (pywebview, on Windows' own Edge engine). The page is
handed to the window as text and talks to Python through pywebview's bridge: nothing listens on a port."""

from __future__ import annotations

import html
import json
import re
import sys
import threading
from pathlib import Path
from typing import Any

from nitro import brand
from nitro.dashboard import livery, winapp
from nitro.dashboard.api import Api
from nitro.dashboard.safe import logged

WEB = Path(__file__).with_name("web")
TITLE = f"{brand.NAME} {brand.CREDIT}"
BACKGROUND = "#080A0D"  # the dark theme's page colour (web/00_tokens.css), shown until the page has painted
PAGE_LIMIT = 1_000_000  # characters: WebView2 takes 2 MB of text, held at two bytes a character
_STYLE_MARK = "/*STYLE*/"
_SCRIPT_MARK = "/*SCRIPT*/"
_DATA_MARK = "/*BOOT*/null"
_FONTS_MARK = "/*FONTS*/"
_EMBLEMS_MARK = "/*EMBLEMS*/[]"
_LOGO_MARK = "<!--LOGO-->"
_NAME_MARK = "<!--NAME-->"
_CREDIT_MARK = "<!--CREDIT-->"


def style() -> str:
    """The page's style: the parts in `web/`, joined in name order, without their comments."""
    return re.sub(r"/\*.*?\*/\n?", "", _joined("css"), flags=re.DOTALL)


def script() -> str:
    """The page's script: the parts in `web/`, joined in name order into one script (they share names),
    without the lines that hold only a comment: the window takes a page of limited size."""
    return re.sub(r"^[ \t]*//.*\n", "", _joined("js"), flags=re.MULTILINE)


def _emblems() -> str:
    """The emblems' drawings for the script; none in a damaged install (the bots show a plain one)."""
    try:
        marks = json.loads(livery.MARKS.read_text(encoding="utf-8"))
        return json.dumps(
            [{k: str(m[k]) for k in ("key", "name", "a", "b")} for m in marks], separators=(",", ":")
        )
    except (OSError, ValueError, KeyError, TypeError):
        return "[]"


def page_source() -> str:
    """The page as its files make it, before the fonts and the first data are put in: `web/page.html` with
    the brand's logo, name and credit where they are marked, and the style and the script inside."""
    shell = (WEB / "page.html").read_text(encoding="utf-8")
    for mark, text in ((_LOGO_MARK, brand.logo()), (_NAME_MARK, brand.NAME), (_CREDIT_MARK, brand.CREDIT)):
        shell = shell.replace(mark, text if mark == _LOGO_MARK else html.escape(text))
    script_text = script().replace(_EMBLEMS_MARK, _emblems(), 1)
    return shell.replace(_STYLE_MARK, style(), 1).replace(_SCRIPT_MARK, script_text, 1)


def _listed(bot: dict[str, Any]) -> dict[str, Any]:
    """A bot as the page carries it: without what the Bots page does not show. The first answer of `home`,
    a moment later, has all of it."""
    out = dict(bot)
    if start := out.get("start"):
        shown = {"kind", "done", "problem"} | ({"chip", "line"} if start.get("kind") == "from" else set())
        out["start"] = {key: value for key, value in start.items() if key in shown and value}
    if out.get("livery"):
        out["livery"] = {key: value for key, value in out["livery"].items() if key != "number"}
    return out


def page(api: Api) -> str:
    """The dashboard page with its main font inside and what it shows first (so it paints at once, before the
    bridge is up). The other fonts follow through the bridge (`late_fonts`): the window takes a page of
    limited size."""
    home = api.home()
    if home.get("bots"):
        home = {**home, "bots": [_listed(bot) for bot in home["bots"]]}
    shell = page_source().replace(_FONTS_MARK, brand.font_faces("Archivo"), 1)

    def written(first: dict[str, Any]) -> str:
        boot = json.dumps(first, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
        return shell.replace(_DATA_MARK, boot, 1)

    whole = written(home)
    # With a long list of bots the page comes without it and asks for it at once.
    return whole if len(whole) < PAGE_LIMIT else written({**home, "bots": [], "bots_follow": True})


def _joined(kind: str) -> str:
    return "\n".join(part.read_text(encoding="utf-8") for part in sorted(WEB.glob(f"[0-9][0-9]_*.{kind}")))


def run(project: Path, runs: Path, debug: bool = False) -> int:
    try:
        import webview
    except ImportError as err:
        print(
            "A part NitroLearn needs for its window is missing. Your bots are safe. Install NitroLearn "
            "again into the same folder."
        )
        print(f"Details: the window needs pywebview ({err})")  # for start-log.txt; the box does not show it
        if sys.stdout is not None and sys.stdout.isatty():  # only for someone who typed the command
            print("Or: .venv\\Scripts\\python -m pip install pywebview tomlkit")
        return 1
    # One dashboard per runs folder (two would act on the same bots): a second start brings the open one
    # to the front instead.
    instance = winapp.claim(runs)
    if instance is None:
        print("The dashboard is already open: it is brought to the front.")
        winapp.summon(runs)
        return 0
    try:
        if winapp.goes_for_webview2():
            return 0
        winapp.set_app_id()  # before the window exists, so the taskbar shows NitroLearn, not Python
        api = Api(project, runs)
        threading.Thread(target=api._clear_deleted, daemon=True).start()
        window = webview.create_window(
            TITLE,
            html=page(api),
            js_api=api,
            width=1440,
            height=920,
            min_size=(900, 640),
            background_color=BACKGROUND,
            text_select=True,  # the console, banners and errors can be selected and copied
        )
        api._window = window
        winapp.dress(window, instance)
        with logged(instance.folder):
            winapp.start(webview, debug)
    finally:
        instance.release()
    return 0
