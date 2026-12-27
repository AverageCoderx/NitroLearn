"""What each setting's row says of it (its title, help, explanations, choices, default) is the same for every
bot and most of what a bot's page is sent: the page asks for it once (`InfoApi.settings_base`), and from then
on `Api.bot` leaves it out."""

from __future__ import annotations

import functools
import hashlib
import json
from typing import Any

from nitro.config.schema import NitroConfig
from nitro.dashboard import describe

PART = "settings_base"  # its name among the digests the page sends


def _items(sections: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for section in sections:
        found |= {item["path"]: item for item in section["items"]} | _items(section["sections"])
    return found


@functools.cache
def base() -> tuple[str, dict[str, dict[str, Any]]]:
    """The digest of, and every setting (its path -> its row's data) as in, an empty settings file."""
    items = _items(describe.describe(NitroConfig(), "", locked=False))
    text = json.dumps(items, sort_keys=True, default=str).encode()
    return hashlib.blake2b(text, digest_size=12).hexdigest(), items


def _alike(one: Any, two: Any) -> bool:
    """Equal and of one type: 1, 1.0 and True are equal in Python, but not on the page."""
    if type(one) is not type(two):
        return False
    if isinstance(one, list | tuple):
        return len(one) == len(two) and all(map(_alike, one, two))
    return bool(one == two)


def _slim(section: dict[str, Any], known: dict[str, dict[str, Any]]) -> dict[str, Any]:
    items = []
    for item in section["items"]:
        same = known.get(item["path"], {})
        if same.keys() <= item.keys():  # else the page could not tell that one is missing
            item = {k: v for k, v in item.items() if k == "path" or k not in same or not _alike(v, same[k])}
        items.append(item)
    return {**section, "items": items, "sections": [_slim(s, known) for s in section["sections"]]}


def without_known(out: dict[str, Any], have: dict[str, str] | None) -> dict[str, Any]:
    """The answer `out` of `Api.bot`: for a page that holds the base (`have`), each setting without what is as
    in the base (`slim`)."""
    if have and out.get("settings") and have.get(PART) == base()[0]:
        out["settings"] = [_slim(section, base()[1]) for section in out["settings"]]
        out["slim"] = True
    return out
