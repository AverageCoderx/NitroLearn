"""The settings a run changed, over its agent steps: one line in `settings_history.jsonl`
each time the trainer starts with other settings than the save it starts from. The dashboard's charts mark it.

Each line holds the changes against that save, so nothing here needs an earlier line. A run that resumes from
an earlier save (a rollback) plays those steps again: a line drops every line past its step when read. Two
lines at one step both count when the second started from what the first had become (the change was saved
before any training), else the second replaces the first (the same save started again). A run older than this
file gets its earlier lines from its saves' recorded settings, once, at its first start with this version; the
dashboard reads them the same way until then, without PyTorch."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

from nitro.config.schema import NitroConfig
from nitro.runs import RunFolder, all_settings, numbered, setting_changes

log = logging.getLogger(__name__)

FILE = "settings_history.jsonl"  # in the run folder
# Settings only a new run reads: a resume does not report them as changed.
STARTING_ONLY = (
    "start_from.enabled",
    "start_from.run",
    "start_from.at",
    "start_from.parts",
    "pretrain.enabled",
    "pretrain.replays",
    "pretrain.limit",
    "pretrain.passes",
    "pretrain.team_sizes",
    "pretrain.batch_replays",
    "pretrain.keep_batches",
    "pretrain.workers",
    "pretrain.continue_from",
    "pretrain.new_only",
)
_THINGS = ("state_setters", "lessons")  # lists of things known by name, not by place


def _read_later(flat: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in flat.items() if k not in STARTING_ONLY and not k.startswith("paths.")}


def _digest(flat: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(flat, sort_keys=True, default=str).encode()).hexdigest()[:12]


def changes(saved: dict[str, Any], now: dict[str, Any], moved: bool = False) -> list[dict[str, Any]]:
    """What differs between two `all_settings`: {"key": the setting ("ppo.entropy", "rewards.goal",
    "state_setters.kickoff"), and "from" and "to" (settings, a reward's weight), "text" (rewards and the other
    lists' things)}. A setting only one side has came or went with an update of NitroLearn: no change."""
    saved, now = _read_later(saved), _read_later(now)
    found = _reward_changes(saved.get("rewards") or [], now.get("rewards") or [])
    for name in _THINGS:
        found += _thing_changes(name, saved.get(name) or [], now.get(name) or [])
    lists = {"rewards", *_THINGS}
    old, new = (
        {k: v for k, v in flat.items() if k in saved and k in now and k not in lists} for flat in (saved, now)
    )
    return found + [
        {"key": key, "from": was, "to": is_now} for key, was, is_now in setting_changes(old, new, moved)
    ]


def _reward_changes(before: list[Any], after: list[Any]) -> list[dict[str, Any]]:
    """Each reward added, taken out, switched on or off, or paid otherwise, by its name in the metrics."""

    def named(items: list[Any]) -> tuple[dict[str, dict[str, Any]], set[str]]:
        items = [i for i in items if isinstance(i, dict)]
        on = [i for i in items if i.get("enabled", True) is not False]
        names = [_reward_name(i) for i in on]
        return dict(zip(numbered(names), on, strict=True)), {_reward_name(i) for i in items if i not in on}

    (old, old_off), (new, new_off) = named(before), named(after)
    found: list[dict[str, Any]] = []

    def add(label: str, kind: str, text: str, **more: Any) -> None:
        found.append({"key": f"rewards.{label}", "kind": kind, "text": text, **more})

    for label in sorted(old.keys() - new.keys()):
        add(label, "off", "switched off" if _reward_name(old[label]) in new_off else "removed")
    for label in sorted(new.keys() - old.keys()):
        weight = new[label].get("weight", 1.0)
        how = "switched on" if _reward_name(new[label]) in old_off else "added"
        add(label, "on", f"{how}, weight {_show(weight)}", to=weight)
    for label in sorted(old.keys() & new.keys()):
        was, is_now = old[label], new[label]
        a, b = was.get("weight", 1.0), is_now.get("weight", 1.0)
        if a != b:
            add(label, "weight", f"weight {_show(a)} -> {_show(b)}", **{"from": a, "to": b})
        if text := _field_changes(was, is_now, but=("weight", "enabled")):
            add(label, "settings", text)
    return found


def _reward_name(reward: dict[str, Any]) -> str:
    name = str(reward.get("name", ""))
    return str(reward.get("title") or name) if name == "built" else name


def _field_changes(was: dict[str, Any], now: dict[str, Any], but: tuple[str, ...] = ()) -> str:
    """The fields that differ, in words. One that only one side has came with an update of NitroLearn."""
    fields = [f for f in now if f in was and f not in but and was[f] != now[f]]
    more = f" (+{len(fields) - 4} more)" if len(fields) > 4 else ""
    return "; ".join(_setting_text(f, was[f], now[f]) for f in fields[:4]) + more


def _thing_changes(name: str, before: list[Any], after: list[Any]) -> list[dict[str, Any]]:
    def named(items: list[Any]) -> dict[str, dict[str, Any]]:
        items = [i for i in items if isinstance(i, dict)]
        labels = numbered(
            [str(i.get("name") or i.get("specialist") or i.get("run") or "item") for i in items]
        )
        return dict(zip(labels, items, strict=True))

    old, new = named(before), named(after)
    found = []
    for label in [*(k for k in old if k not in new), *(k for k in new if k not in old)]:
        found.append({"key": f"{name}.{label}", "text": "added" if label in new else "removed"})
    for label in [k for k in new if k in old]:
        if text := _field_changes(old[label], new[label]):
            found.append({"key": f"{name}.{label}", "text": text})
    return found


def _show(value: Any) -> str:
    if isinstance(value, str) and re.match(r"/|[A-Za-z]:[\\/]|\\\\", value):
        return re.split(r"[\\/]", value.rstrip("\\/"))[-1]  # a file by its name, never this PC's folders
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        value = int(value)
    if isinstance(value, int) and abs(value) >= 10_000:
        return f"{value:,}"
    return f"{value:g}" if isinstance(value, float) else str(value)


def _setting_text(key: str, was: Any, now: Any) -> str:
    words = key.replace("_", " ")
    if isinstance(was, dict | list) or isinstance(now, dict | list):
        return f"{words} changed"
    return f"{words} {_show('-' if was is None else was)} -> {_show('-' if now is None else now)}"


def _follow(lines: list[dict[str, Any]], entry: dict[str, Any]) -> list[dict[str, Any]]:
    """The lines still in effect once `entry` came after them."""
    kept = [line for line in lines if line["steps"] <= entry["steps"]]
    while kept and kept[-1]["steps"] == entry["steps"] and kept[-1].get("now", "") != entry.get("was"):
        kept.pop()
    return kept


def read(root: Path) -> list[dict[str, Any]]:
    """The changes in effect, in step order: {"steps", "at", "changes"}, and for one known only from the
    saves, "by" (the save it was in effect by) and "until" (when that save was made)."""
    try:
        text = (root / FILE).read_text(encoding="utf-8")
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for line in text.splitlines():
        try:
            entry = json.loads(line)
            entry["steps"] = int(entry["steps"])
        except (ValueError, KeyError, TypeError):
            continue
        if isinstance(entry.get("changes"), list):
            out = [*_follow(out, entry), entry]
    return [entry for entry in out if entry["changes"]]


def record(folder: RunFolder, state: dict[str, Any] | None, written: NitroConfig, agent_steps: int) -> None:
    """Notes what a run (re)starts with at `agent_steps` that its save `state` had otherwise. Never stops
    training: a file that cannot be written is logged and skipped."""
    root = folder.root
    try:
        file = root / FILE
        if not file.exists():
            _append(file, from_saves(root, before=agent_steps) if state else [])
        now = all_settings(written, root)
        saved = (state or {}).get("all_settings") or now
        found = changes(saved, now, _moved_here(root))
        entry = {
            "steps": int(agent_steps),
            "at": round(time.time()),
            "from": "start",
            "was": _digest(_read_later(saved)),
            "now": _digest(_read_later(now)),
            "changes": found,
        }
        lines = read(root)
        if found or len(_follow(lines, entry)) < len(lines):  # an empty line only drops what was undone
            _append(file, [entry])
    except Exception as error:
        log.warning("Could not note the settings in %s: %s", root / FILE, error)


def _append(file: Path, entries: list[dict[str, Any]]) -> None:
    with file.open("a", encoding="utf-8") as out:
        for entry in entries:
            out.write(json.dumps(entry, separators=(",", ":"), default=str) + "\n")


def _moved_here(root: Path) -> bool:
    try:
        return "unpacked" in json.loads((root / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False


def from_saves(root: Path, before: float = float("inf")) -> list[dict[str, Any]]:
    """History lines made from the run's saves up to step `before`: each save whose settings differ from the
    save before it, placed at the save before it (a run resumes from a save, so a change takes effect at one).
    When saves between were deleted it may have been made at any from that one on."""
    from nitro.dashboard.bots import saved_settings

    found = []
    moved = _moved_here(root)
    last: tuple[int, float, dict[str, Any]] | None = None
    for save in RunFolder(root).complete_checkpoints():
        if int(save.name) > before:
            break
        flat = saved_settings(save / "state.pt")
        if not flat:
            continue
        made = (save / "state.pt").stat().st_mtime
        if last is not None and (what := changes(last[2], flat, moved)):
            found.append(
                {
                    "steps": last[0],
                    "by": int(save.name),
                    "at": round(last[1]),
                    "until": round(made),
                    "from": "save",
                    "changes": what,
                }
            )
        last = int(save.name), made, flat
    return found
