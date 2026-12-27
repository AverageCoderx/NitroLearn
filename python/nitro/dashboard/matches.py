"""Play a match, on a bot's page: the choices of the form, the `nitro play-match` command they make, and
how the match goes (nitro.rlbot_match writes it)."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

from nitro import rlbot_match
from nitro.config.schema import NitroConfig
from nitro.dashboard import bots
from nitro.rlbot_match import ITSELF, LENGTHS, MAPS, SKILLS, YOU
from nitro.runs import RunFolder

KEPT = ("versus", "size", "team", "minutes", "map", "launcher", "rival", "folder")


@functools.cache
def shops() -> list[str]:
    return rlbot_match.shops()


def sizes(config: NitroConfig) -> list[int]:
    """The game sizes the bot can play: those it trained on."""
    return [n for n in sorted(config.env.team_sizes or (config.env.team_size,)) if n <= 3]


def refusal(name: str, config: NitroConfig) -> str:
    """Why the bot cannot play a match at all, or ""."""
    if not config.env.opponents:
        return f"{name} trains without an opponent, so it does not know what to do in a match against one"
    if not sizes(config):
        return f"{name} plays {config.env.sizes_label}, which is too big for a match here"
    return ""


def about(folder: RunFolder) -> dict[str, Any]:
    """What the form and the page need: the sizes, the choices of the last match, what was played, and why
    the bot cannot play."""
    config = bots.listed_settings(folder)[0]
    last = rlbot_match.read_status(folder.root) or {}
    played = rlbot_match.results(folder.root)
    mine = [one for one in played if one.get("you")]
    return {
        "sizes": sizes(config) if config is not None else [],
        "refused": refusal(folder.root.name, config) if config is not None else "",
        "options": last.get("options") or {},
        "tried": bool(last) or bool(played),
        "shops": shops(),
        "maps": list(MAPS.items()),
        "skills": list(SKILLS.items()),
        "played": played[:8],
        "you": {
            "matches": len(mine),
            "won": sum(one["score"][1] > one["score"][0] for one in mine),
            "lost": sum(one["score"][1] < one["score"][0] for one in mine),
        },
    }


def plan(
    folder: RunFolder, config: NitroConfig, options: dict[str, Any], runs: Path, project: Path
) -> tuple[list[str], dict[Path, str], dict[str, Any]]:
    """The command for the choices, the status file it starts from, and what the page keeps."""
    name = folder.root.name
    if not folder.complete_checkpoints():
        raise ValueError(f"{name} has no save yet to play")
    if why := refusal(name, config):
        raise ValueError(why)
    size, minutes = int(options.get("size") or sizes(config)[0]), int(options.get("minutes", 5))
    versus, team = str(options.get("versus") or YOU), str(options.get("team") or "blue")
    arena, launcher = str(options.get("map") or "Stadium_P"), str(options.get("launcher") or "auto")
    if size not in sizes(config):
        raise ValueError(f"{name} plays {config.env.sizes_label} only")
    if minutes not in LENGTHS or team not in ("blue", "orange") or arena not in MAPS:
        raise ValueError("pick the match from the lists")
    if launcher not in ("auto", "Epic", "Steam"):
        raise ValueError("pick where Rocket League is from")
    chosen = versus
    if versus == "bot":
        rival = str(options.get("rival") or "")
        if not rival:
            raise ValueError("pick the bot it plays against")
        if not RunFolder(runs / rival).complete_checkpoints():
            raise ValueError(f"{rival} has no save yet to play")
        chosen = f"bot:{rival}"
    elif versus == "folder":
        chosen = str(options.get("folder") or "").strip().strip('"')
        if not chosen:
            raise ValueError("pick the other bot's folder (the one with its bot.toml)")
        path = Path(chosen)
        found = path.parent if path.suffix == ".toml" else path
        if why_not := rlbot_match.folder_problem(found):
            raise ValueError(f"{found.name or found} cannot play: {why_not}")
    elif versus not in (YOU, ITSELF) and versus.partition(":")[2] not in SKILLS:
        raise ValueError("pick who it plays against")
    args = ["play-match", name, "--runs", str(runs), "--versus", chosen, "--size", str(size), "--team", team]
    args += ["--minutes", str(minutes), "--map", arena, "--launcher", launcher]
    kept = {key: options[key] for key in KEPT if key in options}
    first = rlbot_match.Status(folder.root / rlbot_match.STATUS, {"bot": name, "options": kept})
    return args, {first.file: json.dumps(first.view())}, {"options": kept}


def stop(folder: RunFolder) -> None:
    """Asks the match to end; its command closes what it opened (RLBot's server, not Rocket League)."""
    (folder.root / rlbot_match.STOP).touch()


def state(folder: RunFolder, options: dict[str, Any]) -> dict[str, Any]:
    """How the match goes, for the page; the failure's reason in the page's own words."""
    found = rlbot_match.read_status(folder.root) or {}
    return {"match": found | {"options": options}}


def headline(match: dict[str, Any]) -> str:
    """The match in a sentence, for the note on the bot's page."""
    score = match.get("score")
    if match.get("phase") != "ended" or not score:
        return "the match was stopped"
    own, theirs = score[match["team"]], score[1 - match["team"]]
    if match.get("you") is not None:
        return f"you {'won' if theirs > own else 'lost' if theirs < own else 'drew'} {theirs} to {own}"
    if match["versus"] == ITSELF:
        return f"Blue {score[0]}, Orange {score[1]}"
    word = "won" if own > theirs else "lost" if own < theirs else "drew"
    return f"it {word} {own} to {theirs} against {match['versus']}"
