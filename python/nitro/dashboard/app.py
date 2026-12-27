"""`nitro dashboard`: the dashboard in its own window (pywebview, on Windows' own Edge engine). The page is
handed to the window as text and talks to Python through pywebview's bridge: nothing listens on a port."""

from __future__ import annotations

import base64
import html
import json
import re
import sys
import threading
import zlib
from collections.abc import Callable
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
_DATA_LINE = f"const BOOT = {_DATA_MARK};\n"
_FONTS_MARK = "/*FONTS*/"
_EMBLEMS_MARK = "/*EMBLEMS*/[]"
_LOGO_MARK = "<!--LOGO-->"
_NAME_MARK = "<!--NAME-->"
_CREDIT_MARK = "<!--CREDIT-->"


def style() -> str:
    """The page's style: the parts in `web/`, joined in name order, without their comments."""
    return re.sub(r"/\*.*?\*/\n?", "", _joined("css"), flags=re.DOTALL)


def _without_notes(text: str) -> str:
    return re.sub(r"^[ \t]*//.*\n", "", text, flags=re.MULTILINE)


def script() -> str:
    """The page's script: the parts in `web/`, joined in name order into one script (they share names),
    without the lines that hold only a comment: the window takes a page of limited size."""
    return _without_notes(_joined("js"))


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


def _packed(source: str) -> str:
    """`source` (`page_source`) with its script packed, a third of its size: `web/unpack.js` opens it in the
    page. The first data stay readable, before it."""
    before, rest = source.split("<script>\n", 1)
    text, after = rest.rsplit("</script>", 1)
    raw = text.replace(_DATA_LINE, "", 1).encode()
    squeeze = zlib.compressobj(6, zlib.DEFLATED, -15)
    packed = base64.b64encode(squeeze.compress(raw) + squeeze.flush()).decode()
    unpack = _without_notes((WEB / "unpack.js").read_text(encoding="utf-8"))
    run = f'unpackScript("{packed}", {len(raw)});'
    return f"{before}<script>\n{_DATA_LINE}</script>\n<script>\n{unpack}{run}\n</script>{after}"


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
    shell = _packed(page_source()).replace(_FONTS_MARK, brand.font_faces("Archivo"), 1)

    def written(first: dict[str, Any]) -> str:
        boot = json.dumps(first, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
        return shell.replace(_DATA_MARK, boot, 1)

    whole = written(home)
    # With a long list of bots the page comes without it and asks for it at once.
    return whole if len(whole) < PAGE_LIMIT else written({**home, "bots": [], "bots_follow": True})


def _joined(kind: str) -> str:
    return "\n".join(part.read_text(encoding="utf-8") for part in sorted(WEB.glob(f"[0-9][0-9]_*.{kind}")))


def _first_page(api: Api) -> str:
    try:
        api.find_lost_bots()
    except (OSError, ValueError) as err:  # never keeps the dashboard from opening
        print("NitroLearn could not look for bots whose files are damaged.")
        print(f"Details: {err}")
    return page(api)


class PageAhead:
    """The page, put together in a thread of its own while the window waits for Windows' browser part.
    pywebview fires `before_show` when that wait begins, and asks its window for `html` once the part is
    ready: there it waits for the page if need be. The thread does not start sooner: Python runs one thread at
    a time, so it would only hold up the making of the window."""

    def __init__(self, build: Callable[[], str]) -> None:
        self._build = build
        self._text = ""
        self._asked = False
        self._window: Any = None
        self.failed: Exception | None = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def begin(self) -> None:
        """Starts putting the page together, the first time it is called."""
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(target=self._work, name="dashboard-page", daemon=True)
                self._thread.start()

    def _work(self) -> None:
        try:
            self._text = self._build()
        except Exception as err:  # said by `run` once the window has closed
            self.failed = err

    def join(self) -> None:
        """Waits until the page, once begun, is made or has failed."""
        if self._thread is not None:
            self._thread.join()

    def text(self) -> str:
        """The page, once it is there; "" when it could not be made."""
        self._asked = True
        self.begin()
        self.join()
        return self._text

    def give(self, window: Any) -> None:
        """Makes `window` (a pywebview Window that has no page yet) take its page from here."""
        kind = type(window)
        late = property(lambda _: self.text(), lambda *_: None)
        try:
            window.__class__ = type(kind.__name__, (kind,), {"html": late, "__module__": kind.__module__})
        except TypeError:  # a window of another make: it gets the page now
            window.html = self.text()
        self._window = window
        events = getattr(window, "events", None)
        for name, hook in (("before_show", self.begin), ("loaded", self._check)):
            if (event := getattr(events, name, None)) is not None:
                event += hook

    def _check(self) -> None:
        """When the window has loaded: closes it when there is no page, and hands the page over if this
        pywebview did not ask for it."""
        asked, text = self._asked, self.text()
        if self.failed is not None:
            self._window.destroy()
        elif not asked:
            self._window.load_html(text)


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
        ahead = PageAhead(lambda: _first_page(api))
        try:
            window = webview.create_window(
                TITLE,
                html="<!doctype html>",  # `ahead` puts the page in its place
                js_api=api,
                width=1440,
                height=920,
                min_size=(640, 480),  # half of a small screen; every page fits it
                background_color=BACKGROUND,
                text_select=True,  # the console, banners and errors can be selected and copied
            )
            api._window = window
            winapp.dress(window, instance)
            ahead.give(window)
            with logged(instance.folder):
                winapp.start(webview, debug)
        finally:
            ahead.join()
        if ahead.failed is not None:
            raise ahead.failed
    finally:
        instance.release()
    return 0
