"""Changes made in the dashboard, written into a bot's settings file only on Apply (the user chooses
when). The file keeps its comments and layout: only the changed lines change."""

from __future__ import annotations

import contextlib
import functools
import math
import os
import re
import secrets
import time
import tomllib
from collections.abc import Iterable
from decimal import Decimal
from pathlib import Path
from typing import Any

import tomlkit
from tomlkit.items import Table

from nitro import problems as nitro_problems
from nitro.config.loader import ConfigError, ConfigIssue, parse_toml
from nitro.config.schema import NitroConfig
from nitro.dashboard import describe, layout


class EditError(ValueError):
    """A value the setting cannot take, in plain English."""


def convert(item: dict[str, Any], raw: Any) -> Any:
    """The dashboard's input for `item` (one setting described by `describe`) as the settings file holds it;
    None leaves the setting unwritten (its default)."""
    kind = item["kind"]
    empty = raw is None or (isinstance(raw, str) and raw.strip() == "" and kind != "text")
    if empty and item["nullable"]:
        return None
    if empty and kind != "bool":
        # Left empty, the line (and its comment) would go and the setting take its default unseen.
        none = ": write [] for none" if kind in ("numbers", "words") else ""
        raise EditError(f"it needs a value{none} (Undo puts back the one in the file)")
    try:
        if kind == "bool":
            return bool(raw)
        if kind == "int":
            digits = ungrouped(raw)
            if re.fullmatch(r"[+-]?\d+", digits):
                return _bounded(item, int(digits))  # exact, however many digits
            number = _finite(float(digits))
            if number != int(number):
                raise EditError("a whole number is needed")
            return _bounded(item, int(number))
        if kind == "float":
            return _bounded(item, _finite(float(ungrouped(raw))))
        if kind == "numbers":
            text = raw if isinstance(raw, list) else str(raw).strip("[] ")
            if isinstance(text, str) and ", " in text and re.search(r"\d,\d", text):
                # "1,024, 1,024": a comma inside a number as well as between them.
                raise EditError("write each number without commas (1024 or 1_024), with ', ' between them")
            parts = text if isinstance(text, list) else text.replace(",", " ").split()
            numbers = [_finite(float(str(p).replace("_", ""))) for p in parts]
            return [int(n) if n == int(n) else n for n in numbers]
        if kind == "words":
            words = raw if isinstance(raw, list) else str(raw).strip("[] ").split(",")
            return [w.strip(" '\"") for w in words if w.strip(" '\"")]
        if kind == "choice":
            for option in item["options"]:
                if str(option) == str(raw):
                    return option
            raise EditError("pick one of " + ", ".join(str(o) for o in item["options"]))
        if kind == "path":
            return str(raw).strip().strip('"').strip("'")  # Windows' "Copy as path" adds quotes
        if kind == "text":
            return str(raw)
    except (TypeError, ValueError, OverflowError) as err:
        if isinstance(err, EditError):
            raise
        raise EditError(f"'{raw}' is not {_kind_words(kind)}") from err
    raise EditError("this one cannot be changed on this page")


# A number written with commas between groups of three digits (1,000,000 or 1,000.5).
_GROUPED = re.compile(r"[+-]?[1-9]\d{0,2}(,\d{3})+(\.\d*)?([eE][+-]?\d+)?")


# An amount as people and this page write it: 2k, 1.5M, 500 million, 8.1B.
_SHORT = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*(k|thousand|m|mio|million|b|bn|billion)", re.IGNORECASE)
_TIMES = {"k": 10**3, "t": 10**3, "m": 10**6, "b": 10**9}


def ungrouped(raw: Any) -> str:
    """`raw` without its digit-group marks (_ or a thousands comma), a short amount (2k, 1.5M) written out.
    Any other comma is a decimal comma (0,0003), which is refused rather than read as a much bigger number."""
    text = str(raw).strip().replace("_", "")
    if short := _SHORT.fullmatch(text):
        amount = Decimal(short[1]) * _TIMES[short[2][0].lower()]
        return f"{amount:f}".rstrip("0").rstrip(".") if amount % 1 else str(int(amount))
    if "," in text:
        if not _GROUPED.fullmatch(text):
            raise EditError("use a dot for the decimal point (0.0003, not 0,0003)")
        text = text.replace(",", "")
    return text


def _finite(number: float) -> float:
    if not math.isfinite(number):
        raise EditError("a finite number is needed")
    return number


def _bounded(item: dict[str, Any], number: float) -> Any:
    low, high = item.get("minimum"), item.get("maximum")
    if low is not None and number < low:
        raise EditError(f"the smallest allowed is {_limit(low)}")
    if high is not None and number > high:
        raise EditError(f"the largest allowed is {_limit(high)}")
    return number


def _limit(number: float) -> str:
    """A limit as a person reads it: 1,000,000 rather than 1e+06 (a tiny one such as 1e-08 stays so)."""
    return f"{int(number):,}" if float(number).is_integer() else f"{number:g}"


def _kind_words(kind: str) -> str:
    return {
        "int": "a whole number",
        "float": "a number",
        "numbers": "a list of numbers like 1024, 1024",
    }.get(kind, "a value this setting takes")


def written(text: str, changes: dict[str, Any]) -> str:
    """`text` (a settings file) with `changes` (dotted path -> value, None to remove the line) written in."""
    doc = tomlkit.parse(text)
    for path, value in changes.items():
        *sections, key = path.split(".")
        table: Any = doc
        for name in sections:
            if name not in table:
                if value is None:
                    break
                table[name] = tomlkit.table()
            table = table[name]
        else:
            if value is None:
                if key in table:
                    del table[key]
            else:
                table[key] = value
    return tomlkit.dumps(doc)


def replaced(text: str, name: str, values: dict[str, Any], comment: str) -> str:
    """`text` with its table [name] (of plain values) written anew as `values` under a comment line, at the
    end: the old table goes with its comments, those on its lines and those just above its header (they were
    about the old values)."""
    lines = text.splitlines(keepends=True)
    header = re.compile(rf"^\s*\[\s*{re.escape(name)}\s*\]\s*(#.*)?$")
    first = next((i for i, line in enumerate(lines) if header.match(line)), None)
    if first is not None:
        end = next((i for i in range(first + 1, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
        while end > first + 1 and lines[end - 1].lstrip().startswith("#"):
            end -= 1  # the next table's own comments
        while first > 0 and lines[first - 1].lstrip().startswith("#"):
            first -= 1
        lines[first:end] = []
    doc = tomlkit.parse("".join(lines))
    if name in doc:  # written as dotted keys or inline
        del doc[name]
    table = tomlkit.table()
    table.add(tomlkit.comment(comment))
    for key, value in values.items():
        table.add(key, value)
    doc.add(name, table)
    return tomlkit.dumps(doc)


def problems(text: str, file: Path, base_dir: Path) -> list[str]:
    """What is wrong with `text` as a settings file, one plain-English line each (empty when fine)."""
    return [issue.describe() for issue in issues(text, file, base_dir)]


def issues(text: str, file: Path, base_dir: Path) -> list[ConfigIssue]:
    """What is wrong with `text` as a settings file, each problem with the setting it is about."""
    try:
        parse_toml(text, NitroConfig, file=file, base_dir=base_dir)
    except ConfigError as err:
        return list(err.issues)
    except Exception as err:  # a file tomlkit wrote but the reader refuses: say it, never crash the window
        return [ConfigIssue("", nitro_problems.from_error(err).text)]
    return []


def said(issue: ConfigIssue, path: str) -> str:
    """A problem met while changing the setting at `path`, in the page's words: the settings by their titles,
    without the file's line numbers."""
    section = issue.path.partition(".")[0]

    def named(match: re.Match[str]) -> str:
        word = match.group()
        title = describe.title(word) or describe.title(f"{section}.{word}")
        return f'"{title}"' if title else word

    text = re.sub(r"\b[a-z]\w*(?:\.\w+)+\b|\b[a-z]+_\w+\b", named, issue.message)
    about = re.sub(r"\[\d+\]$", "", issue.path)
    if about == path or not about:
        return text[:1].upper() + text[1:]
    return f"{describe.title(about) or about}{' ' if text.startswith('must ') else ': '}{text}"


_NEEDS = re.compile(r"\b((?:[a-z]\w*\.)?[a-z]\w*) = ('[^']*'|\"[^\"]*\"|true|false|\[\]|\d+(?:\.\d+)?)")


def partners(found: Iterable[ConfigIssue], path: str) -> dict[str, Any]:
    """The other settings that the problems `found`, met on setting `path`, say it needs, with the values they
    name ("needs run.precision = 'fp16'")."""
    out: dict[str, Any] = {}
    for issue in found:
        section = issue.path.partition(".")[0]
        for name, value in _NEEDS.findall(issue.message):
            other = name if "." in name else f"{section}.{name}"
            if other != path and other in layout.SETTINGS:
                out.setdefault(other, tomllib.loads(f"x = {value}")["x"])
    return out


# Where a value many times the one before is more often a slip of the decimal point than meant.
_SLIPS = frozenset(
    {
        *("ppo.policy_lr", "ppo.value_lr", "pretrain.lr", "replay_mix.lr", "ppo.entropy"),
        *("env.num_arenas", "ppo.steps_per_iteration"),
    }
)
SLIP = 10  # times
# What a bot with saves learned to play with: changed later, it plays worse until it has learned the new one.
_LEARNED = {
    "env.tick_skip": "Everything it learned was learned at {old} ticks per decision.",
    "env.action_delay": "Everything it learned was learned with a delay of {old}.",
}
BIG_NETWORKS = 100_000_000  # parameters


def cautions(
    now: NitroConfig, then: NitroConfig, paths: Iterable[str], saves: int, card: bool | None
) -> dict[str, str]:
    """What to look at twice in the waiting changes to `paths`, which take a bot with `saves` saves from the
    settings `now` to `then` (setting path -> one line). They warn and never block: only facts are said.
    `card`: whether training here can use a graphics card, None when not known."""
    out = {}
    for path in paths:
        old, new = _value(now, path), _value(then, path)
        if path in _LEARNED and saves and new != old:
            learned = _LEARNED[path].format(old=old)
            out[path] = f"{learned} It plays worse at first and has to get used to the new one."
        if path in _SLIPS and old and new and old > 0 and new > 0:
            times = max(new / old, old / new)
            if times >= SLIP * 0.999:  # 10 times, whatever the rounding
                than = "the value it has now" if new > old else "smaller than the value it has now"
                out[path] = f"{times:,.0f} times {than}. Is that a typing slip?"
        elif path == "paths.collision_meshes" and new != old and not Path(new).is_dir():
            out[path] = "There is no such folder on this PC, so training will not start."
        elif path == "run.device" and new == "cuda" and card is False:
            out[path] = "This PC has no graphics card training can use, so it will not start. Pick auto."
        elif path == "run.keep_checkpoints" and new < min(old, saves):
            stay = "the newest save stays" if new == 1 else f"the newest {new} saves stay"
            every = then.run.milestone_steps
            but = f", except one per {_steps(every)} steps" if every else ""
            out[path] = f"From its next save on, only {stay}: older saves are deleted for good{but}."
    sized = [p for p in paths if p.startswith("model.") and not isinstance(_value(then, p), str | bool)]
    if sized:
        from nitro.model import parameter_counts  # loads PyTorch

        size = parameter_counts(then)["total"]
        if size >= BIG_NETWORKS > parameter_counts(now)["total"]:
            out[sized[-1]] = big_networks(size)
    return out


def big_networks(size: int) -> str:
    return f"These networks would have {round(size / 1e6):,} million parameters. Is that a typing slip?"


def _steps(count: int) -> str:
    return "billion" if count == 10**9 else f"{count:,}"


def _value(config: NitroConfig, path: str) -> Any:
    return functools.reduce(getattr, path.split("."), config)


def save(file: Path, text: str) -> None:
    """Writes `text` to `file` in one step, so a crash never leaves half a settings file. It is on the disk
    before it takes the old one's place: a power cut never leaves an empty one. Two saves at once each write
    their own. Windows can refuse the swap for a moment while another program (a virus scanner) reads the
    file: tried again then."""
    partial = file.with_name(f"{file.name}.{os.getpid()}-{secrets.token_hex(3)}.partial")
    try:
        with partial.open("w", encoding="utf-8") as out:
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        for attempt in range(10):
            try:
                os.replace(partial, file)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.1)
    finally:
        with contextlib.suppress(OSError):  # there only when it did not take the file's place
            partial.unlink(missing_ok=True)


def table_paths(text: str) -> set[str]:
    """Every dotted key written in `text` (for tests and the editor's 'written here' marks)."""
    found: set[str] = set()

    def walk(table: Any, prefix: str) -> None:
        for key, value in table.items():
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(value, Table | dict):
                walk(value, path)
            else:
                found.add(path)

    walk(tomlkit.parse(text), "")
    return found
