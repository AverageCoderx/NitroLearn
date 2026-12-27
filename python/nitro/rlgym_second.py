"""RLGym 2 projects: how their games, actions, ends and rewards are read for the import
(`rlgym_import`), and the bot that starts from zero with a project's rewards when its network cannot go on."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nitro.config.schema import PROJECT
from nitro.reward_reader.bring import Bringer, toml_lines
from nitro.rlgym_source import PyCall, RlgymSource, Unread

if TYPE_CHECKING:
    from nitro.rlgym_import import RlgymPlan, RlgymSave

# Endings a project may name in either list, and the setting each one is here.
_ENDS = {"NoTouchTimeoutCondition": "no_touch_seconds", "TimeoutCondition": "max_episode_seconds"}


def inside(call: Any, *names: str) -> list[PyCall]:
    """`call` and everything it is made of, as far as it is a call to one of `names`."""
    if isinstance(call, list):
        return [found for item in call for found in inside(item, *names)]
    if not isinstance(call, PyCall):
        return []
    deeper = [f for a in (*call.args, *call.kwargs.values()) for f in inside(a, *names)]
    return [call, *deeper] if call.name in names else deeper


def plan_game(source: RlgymSource, plan: RlgymPlan) -> None:
    """Cars a team and how long an action is held."""
    sizes = inside(source.setter, "FixedTeamSizeMutator")
    if sizes:
        blue, orange = sizes[0].arg(0, "blue_size", 1), sizes[0].arg(1, "orange_size", 1)
        if not all(isinstance(n, int) and not isinstance(n, bool) for n in (blue, orange)):
            plan.refused.append(f"{sizes[0].text} (line {sizes[0].line}): the team sizes could not be read")
            return
        if blue != orange or not 1 <= blue <= 3:
            plan.refused.append(
                f"Its games are {blue} against {orange}. NitroLearn plays 1v1, 2v2 and 3v3, both teams "
                "the same size."
            )
            return
        plan.team_size = blue
    else:
        plan.changed.append("Game: no FixedTeamSizeMutator was found, so it is taken as 1v1.")
    repeats = inside(source.action, "RepeatAction")
    skip = repeats[0].arg(1, "repeats", 8) if repeats else None
    if isinstance(skip, int) and not isinstance(skip, bool) and 1 <= skip <= 32:
        plan.tick_skip = skip
    elif repeats:
        plan.refused.append(f"{repeats[0].text} (line {repeats[0].line}): 'repeats' could not be read")
    else:
        plan.changed.append("Actions: no RepeatAction was found, so an action is held for 8 ticks as usual.")


def plan_actions(source: RlgymSource, plan: RlgymPlan) -> bool:
    """Whether it chooses among the 90 actions of RLGym's LookupTableAction (NitroLearn's own, same order)."""
    if inside(source.action, "LookupTableAction"):
        plan.exact.append(
            "Actions: RLGym's LookupTableAction -> NitroLearn's 90-action table, same order; no masks."
        )
        return True
    what = getattr(source.action, "text", "not found")
    plan.network.append(f"Action parser {what} is not RLGym's LookupTableAction.")
    return False


def plan_rewards(source: RlgymSource, plan: RlgymPlan, meshes: Path | None) -> None:
    reward = source.reward
    pairs: list[tuple[Any, Any]] = [(reward, 1.0)]
    if isinstance(reward, PyCall) and reward.name == "CombinedReward":
        pairs = [(v[0], v[1]) if isinstance(v, list) and len(v) == 2 else (v, 1.0) for v in reward.args]
    bringer = Bringer(source.folder, plan.team_size, plan.tick_skip, meshes)
    for call, weight in pairs:
        if not isinstance(call, PyCall):
            if call is not None:
                plan.to_port.append(f"a reward that could not be read ({getattr(call, 'text', call)})")
            continue
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            plan.to_port.append(f"{call.text}: its weight could not be read")
            continue
        brought = bringer.bring(call.name, call.module, call.args, call.kwargs, float(weight))
        plan.exact += brought.exact
        plan.changed += brought.near
        plan.to_port += brought.left
        if brought.block is not None:
            plan.rewards.append(brought.block)
    if not plan.rewards:
        plan.refused.append("No reward could be carried over; a bot cannot train on without rewards.")


def plan_ends_and_starts(source: RlgymSource, plan: RlgymPlan) -> tuple[float, float]:
    """(seconds without a touch, longest game); 0 is none."""
    found = {"no_touch_seconds": 0.0, "max_episode_seconds": 0.0}
    for calls, cut_short in ((source.terminals, False), (source.truncations, True)):
        for call in calls:
            if isinstance(call, Unread) or not isinstance(call, PyCall):
                plan.to_port.append(f"End condition {getattr(call, 'text', call)}: not read")
                continue
            single = (
                [call] if call.name != "AnyCondition" else [a for a in call.args if isinstance(a, PyCall)]
            )
            for one in single:
                if one.name == "GoalCondition":
                    plan.exact.append("Ends: GoalCondition -> a goal ends the episode.")
                    continue
                seconds = one.arg(0, "timeout_seconds", None)
                if (
                    one.name not in _ENDS
                    or isinstance(seconds, bool)
                    or not isinstance(seconds, (int, float))
                ):
                    plan.to_port.append(
                        f"End condition {one.text} (line {one.line}): add a matching NitroLearn ending"
                    )
                    continue
                found[_ENDS[one.name]] = float(seconds)
                line = f"Ends: {one.name} -> {_ENDS[one.name]} = {seconds:g}, the game cut short"
                (plan.exact if cut_short else plan.changed).append(
                    f"{line}." if cut_short else f"{line} (RLGym counted it as an end of its own)."
                )
    plan.setters = [{"name": "kickoff", "weight": 1.0}]
    known = ("MutatorSequence", "FixedTeamSizeMutator", "KickoffMutator")
    others = [c for c in _parts(source.setter) if c.name not in known]
    if others:
        names = ", ".join(c.name for c in others)
        plan.changed.append(f"Start: {names} -> kickoffs (add a matching start in the Starts tab).")
    else:
        plan.exact.append("Start: KickoffMutator -> kickoff.")
    return found["no_touch_seconds"], found["max_episode_seconds"]


def _parts(call: Any) -> list[PyCall]:
    if not isinstance(call, PyCall):
        return []
    if call.name != "MutatorSequence":
        return [call]
    return [p for a in call.args for p in _parts(a)]


# ---------- a new bot with the project's rewards ----------
def fresh_settings(plan: RlgymPlan, save: RlgymSave | None, no_touch: float, timeout: float) -> str:
    """The settings of a bot that starts from zero: NitroLearn's starter for that game size, with its
    rewards, how often it decides, its ends, how far ahead it looks and its layer sizes."""
    import tomlkit

    from nitro.gigalearn_import import _half_life, _toml_value

    starter = PROJECT / "configs" / "presets" / f"{plan.team_size}v{plan.team_size}_starter.toml"
    text = starter.read_text(encoding="utf-8")
    book = tomlkit.parse(text)
    env, ends, ppo, model = (_table(book, name) for name in ("env", "terminals", "ppo", "model"))
    env["tick_skip"] = plan.tick_skip
    env["action_delay"] = min(1, plan.tick_skip - 1)
    if no_touch:
        ends["no_touch_seconds"] = no_touch
    if timeout:
        ends["max_episode_seconds"] = timeout
    gamma = plan.settings.get("gae_gamma")
    if isinstance(gamma, (int, float)) and not isinstance(gamma, bool) and 0 < gamma < 1:
        ppo["discount_half_life"] = round(_half_life(float(gamma), plan.tick_skip), 3)
    if save is not None:
        model["policy"] = [w.shape[0] for w, _ in save.policy[:-1]]
        model["value"] = [w.shape[0] for w, _ in save.critic[:-1]]
    for name in ("rewards", "state_setters"):
        book.pop(name, None)
    lines = [tomlkit.dumps(book).rstrip()]
    for block in plan.rewards:
        lines += ["", *toml_lines(block, _toml_value)]
    for setter in plan.setters:
        lines += ["", "[[state_setters]]", *(f"{k} = {json.dumps(v)}" for k, v in setter.items())]
    return "\n".join(lines) + "\n"


def _table(book: Any, name: str) -> Any:
    if name not in book:
        book[name] = {}
    return book[name]
