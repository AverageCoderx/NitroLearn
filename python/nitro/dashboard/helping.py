"""The Help page's Python side: the handbook's pages (docs/guide), the training coach of a bot, and the
report for Discord: versions, the last Check this PC, the bot's settings and the end of its console, with
the user's name and folders taken out."""

from __future__ import annotations

import getpass
import importlib.metadata
import os
import platform
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nitro import __version__, problems
from nitro.dashboard import coach
from nitro.dashboard.jobs import read_console
from nitro.dashboard.safe import problem
from nitro.runs import RunFolder

GUIDE = Path("docs") / "guide"
# A handbook page by its file name, or a page of the docs folder above it as "../name.md".
_PAGE = re.compile(r"^(\.\./)?[A-Za-z0-9][A-Za-z0-9_-]*\.md$")
CONSOLE_LINES = 40  # the end of the bot's console in a report
CONSOLE_LEAST = 12  # what stays of it when the report is cut to fit a message
PROBLEM_LINES = 12  # the end of the last problem's technical text
PROBLEM_CHARS = 450  # and at most this much of it, so the console's end and the settings still fit
REPORT_LIMIT = 1900  # Discord's message limit is 2000 characters: a longer report goes as a file
NAME_MIN = 3  # a user name shorter than this is too common a word to take out everywhere


def page_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def slug(text: str) -> str:
    """A heading's or bold phrase's anchor, as the page's reader names it (57_help.js, mdSlug)."""
    return re.sub(r"[^a-z0-9 _-]", "", text.lower()).strip().replace(" ", "-")


def page_entries(page: str, text: str) -> list[dict[str, str]]:
    """What the search box finds of a handbook page: the page, its headings, and the bold phrase a list line
    or a paragraph starts with (a problem, a question, a word explained), each with anchor and text."""
    title = page_title(text, page)
    entries = [{"page": page, "title": title, "label": title, "anchor": "", "text": ""}]
    text = re.sub(r"(?ms)^```.*?^```$", "", text)
    text = re.sub(r"(?m)^(#{1,4} .+)$", r"\n\1\n", text)  # a heading is its line alone
    headings = {slug(words) for words in re.findall(r"(?m)^#{1,4} (.+)$", text)}
    seen = {slug(title)}
    for block in re.split(r"\n(?=\s{0,3}(?:[-*]|\d+\.) )|\n\s*\n", text):
        block = " ".join(block.split())
        heading = re.match(r"#{1,4} (.+)", block)
        found = heading or re.match(r"(?:(?:[-*]|\d+\.) )?\*\*([^*]+)\*\*", block)
        anchor = slug(found[1]) if found else ""
        if found and anchor and anchor not in seen and (heading or anchor not in headings):
            seen.add(anchor)
            label = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", found[1]).replace("`", "").rstrip(":.")
            entries.append({"page": page, "title": title, "label": label, "anchor": anchor, "text": ""})
        entries[-1]["text"] += " " + block
    return entries


class HelpApi:
    """Mixed into `Api`: every public method is callable from the page."""

    _project: Path
    _runs: Path
    _last_checks: dict[str, Any] | None = None

    if TYPE_CHECKING:

        def _folder(self, name: str) -> RunFolder: ...

    def guide_pages(self) -> dict[str, Any]:
        """The handbook's pages in the index's order (docs/guide/README.md's links), each with its title."""
        folder = self._project / GUIDE
        index = folder / "README.md"
        if not index.is_file():
            return {"error": f"the handbook is missing ({GUIDE / 'README.md'})"}
        text = index.read_text(encoding="utf-8")
        pages: list[dict[str, str]] = []
        for found in re.finditer(r"\]\(([a-z0-9-]+\.md)\)", text):
            page = found[1]
            if page not in [p["page"] for p in pages] and (folder / page).is_file():
                title = page_title((folder / page).read_text(encoding="utf-8"), page)
                pages.append({"page": page, "title": title})
        return {"pages": pages, "index": text}

    def guide_page(self, page: str) -> dict[str, Any]:
        """One handbook page's Markdown, by its file name (README.md is the index)."""
        if not _PAGE.match(page):
            return {"error": f"there is no handbook page called {page}"}
        file = self._project / GUIDE / page
        if not file.is_file():
            return {"error": f"there is no handbook page called {page}"}
        text = file.read_text(encoding="utf-8")
        return {"page": page, "title": page_title(text, page), "text": text}

    def guide_index(self) -> dict[str, Any]:
        """Everything the search box finds in the handbook, read once when the window opens."""
        pages = self.guide_pages().get("pages", [])
        folder = self._project / GUIDE
        return {
            "entries": [
                entry
                for p in pages
                for entry in page_entries(p["page"], (folder / p["page"]).read_text(encoding="utf-8"))
            ]
        }

    def coach(self, name: str) -> dict[str, Any]:
        """The training coach's plan and hints for the bot (suggestions only)."""
        try:
            return coach.advise(self._folder(name))
        except (OSError, ValueError) as err:
            return problem(err, "coach", name).view()

    def discord_report(self, name: str = "") -> dict[str, Any]:
        """The report to paste into a Discord message, scrubbed of the user's name and folders. `name`: the
        bot to describe, or none."""
        try:
            folder = self._folder(name) if name else None
        except ValueError as err:
            return {"error": str(err)}
        text = report(self._project, self._runs, folder, self._last_checks)
        return {"text": text, "long": len(text) > REPORT_LIMIT, "checked": self._last_checks is not None}


def versions() -> list[str]:
    lines = [f"NitroLearn {__version__}", f"Python {platform.python_version()}"]
    for package in ("torch", "pywebview"):
        try:
            lines.append(f"{package} {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            lines.append(f"{package}: not installed")
    lines.append(f"System: {platform.system()} {platform.release()} ({platform.machine()})")
    return lines


def report(project: Path, runs: Path, folder: RunFolder | None, checks: dict[str, Any] | None) -> str:
    """The report, what helps most first; the console's oldest lines go when it is too long for a message."""
    parts = ["**NitroLearn report**", "```", *versions(), "```"]
    parts.append("**Check this PC**")
    if checks is None or "checks" not in checks:
        parts.append("(not run yet: press Check this PC, then copy the report again)")
    else:
        lines = [
            f"{c['state'].upper()}: {c['name']}: {c['message']}"
            + (f" ({' '.join(c['details'].split())[:300]})" if c.get("details") else "")
            for c in checks["checks"]
            if c["state"] != "ok"
        ]
        ok = sum(c["state"] == "ok" for c in checks["checks"])
        parts += ["```", f"{ok} checks OK", *lines, str(checks.get("verdict", "")), "```"]
    if (last := problems.newest()) is not None:  # what went wrong last, with its technical text
        tail = [line[:300] for line in last.problem.details.splitlines()[-PROBLEM_LINES:]]
        while len(tail) > 1 and sum(map(len, tail)) > PROBLEM_CHARS:  # its end says most
            tail = tail[1:]
        about = f", {last.bot}" if last.bot and not last.bot.startswith(".") else ""
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(last.at))
        parts += [
            f"**Last problem ({when}{about}):** {last.problem.text}",
            "```",
            *tail,
            "```",
        ]
    if folder is None:
        return scrub("\n".join(parts), project, runs)
    parts.append(f"**Bot: {folder.root.name}**")
    try:
        settings = without_comments(folder.settings.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError) as err:
        settings = f"(its settings could not be read: {type(err).__name__})"
    head = scrub("\n".join(parts), project, runs)
    foot = scrub("\n".join(["Settings:", "```toml", settings, "```"]), project, runs)
    text, _ = read_console(folder.root, 0, limit=20_000)
    tail = scrub(text.rstrip("\n"), project, runs).splitlines()[-CONSOLE_LINES:]
    while True:
        console = (
            f"The console's last {len(tail)} lines:\n```\n" + "\n".join(tail) + "\n```"
            if tail
            else "(no console yet)"
        )
        whole = "\n".join([head, console, foot])
        if len(whole) <= REPORT_LIMIT or len(tail) <= CONSOLE_LEAST:
            return whole
        tail = tail[1:]


def without_comments(toml: str) -> str:
    """A settings file's text without its comments and blank lines (a # inside quotes stays)."""
    if '"""' in toml or "'''" in toml:  # text over several lines: left as it is
        return toml.strip()
    commented = r"""^((?:[^#"']|"(?:\\.|[^"\\])*"|'[^']*')*)#.*"""
    lines = [re.sub(commented, r"\1", line).rstrip() for line in toml.splitlines()]
    return "\n".join(line for line in lines if line)


def scrub(text: str, project: Path, runs: Path, user: str | None = None, home: Path | None = None) -> str:
    """`text` with the user's folders and name replaced by placeholders: NitroLearn's folder, the runs
    folder, the home folder, any Windows or Linux user folder, the folders of any other path (other drives,
    shared folders), e-mail addresses, and the user name wherever it appears."""
    user = user if user is not None else _user()
    home = home if home is not None else Path.home()
    for path, word in ((runs, "<runs>"), (project, "<NitroLearn>"), (home, "<home>")):
        for form in {str(path), str(path).replace("\\", "/"), str(path).replace("/", "\\")}:
            if len(form) > 3:
                text = re.compile(re.escape(form), re.IGNORECASE).sub(word, text)
    # A user folder's name may hold spaces ("Sam Player") or an apostrophe before a letter ("O'Neil"): taken
    # whole up to the next separator.
    part = r"(?:[^\\/\s\"'<>|]|'(?=[^\W\d_]))+"
    text = re.sub(
        rf"(?im)\b([A-Z]:[\\/]+(?:Users|Documents and Settings)[\\/]+)"
        rf"(?:{part}(?: {part})*(?=[\\/\"'<>|]|$)|{part})",
        r"\1<you>",
        text,
    )
    text = re.sub(
        r"(?m)(/home/|/Users/)(?:[^/\s\"'<>]+(?: [^/\s\"'<>]+)*(?=[/\"'<>]|$)|[^/\s\"'<>]+)", r"\1<you>", text
    )
    text = _short_paths(text)
    text = re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}", "<email>", text)
    # The Weights & Biases account: its setting, its console greeting and its run links.
    text = re.sub(r'(?m)^(\s*entity\s*=\s*)(["\']).*?\2', r"\1\2<you>\2", text)
    text = re.sub(r"(?i)(logged in as:?\s+)\S+(\s+\([^)\s]+\))?", r"\1<you>", text)
    text = re.sub(r"(?i)(wandb\.ai/)[^/\s\"'<>]+", r"\1<you>", text)
    if user and len(user) >= NAME_MIN:
        text = re.sub(rf"(?i)(?<![A-Za-z0-9]){re.escape(user)}(?![A-Za-z0-9])", "<you>", text)
    return text


def _short_paths(text: str) -> str:
    """Every other path without the names of its folders: its drive (or `\\\\<pc>`) and its last part stay."""
    drive = r"(?<!\w)[A-Z]:[\\/]+(?![\\/]*(?:Users|Documents and Settings)[\\/])"
    share = r"(?<![^\s\"'=(\[,`])(?:\\{2,}|//)(?=[^\\/\s\"'<>|?]+[\\/])"
    disk = r"(?<![\w.>/])/(?:mnt|media|run/media|Volumes)/"
    start = f"(?P<start>{drive}|{share}|{disk})"

    def short(found: re.Match[str]) -> str:
        start, rest = found["start"], found["rest"]
        between = re.search(r"[\\/]+", rest)
        parts = [p for p in re.split(r"[\\/]+", rest) if p]
        if start.startswith(("\\\\", "//")):
            start += "<pc>" + (between[0] if between else "")
            parts = parts[1:]
        if not parts:
            return start
        return start + "<folder>" + (between[0] + parts[-1] if between and len(parts) > 1 else "")

    for quote in "\"'":  # inside quotes the path ends at the quote, spaces and all
        text = re.sub(rf"(?i)(?<={quote}){start}(?P<rest>[^{quote}\n]*)(?={quote})", short, text)
    # Without quotes a folder's name may hold spaces; the last part ends at a space, or with its line.
    part = r"[^\\/:*?\"<>|\n]+"
    last = r"(?:[^\\/:*?\"<>|\n]+$|[^\\/\s:*?\"'<>|,;)]*)"
    return re.sub(rf"(?im){start}(?P<rest>(?!<)(?:{part}[\\/]+)*{last})", short, text)


def _user() -> str:
    for key in ("USERNAME", "USER", "LOGNAME"):
        if os.environ.get(key):
            return os.environ[key]
    try:
        return getpass.getuser()
    except (OSError, KeyError):
        return ""
