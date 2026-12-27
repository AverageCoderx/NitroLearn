"""What a bot can be taught with one choice (the Rewards tab's "Teach it something"): each goal is a few
rewards and starts, added to what the bot has. The weights are those of the reward sets and practice tasks
that come with NitroLearn, or the ranges their explanations give, next to a goal at 150; a bot whose goal
weighs something else gets them in proportion. Nothing here was measured on whole games.

A reward the bot has already stays as it is; nothing is taken away; everything waits for Apply."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from nitro.config.rewards import custom_kinds
from nitro.dashboard import rewards, starts
from nitro.dashboard.safe import safe as _safe
from nitro.runs import RunFolder

Entries = list[dict[str, Any]]  # as the editor keeps them: {"from": a place in the file or None, "view": ...}
USUAL_GOAL = 150.0  # the goal's weight the numbers below stand next to
AMOUNTS = {"little": 0.5, "normal": 1.0, "lot": 2.0}  # times the weights and the games


@dataclasses.dataclass(frozen=True)
class Goal:
    key: str
    title: str
    about: str  # what the bot will be paid for and practise
    before: str  # what it should do already ("hits the ball"), "" for nothing
    after: str  # what to look for
    rewards: tuple[dict[str, Any], ...] = ()
    # Starts, each with the share of games it gets.
    starts: tuple[tuple[float, dict[str, Any]], ...] = ()
    shows: str = ""  # the reward whose play shows it
    sizes: tuple[int, ...] = (1, 2, 3)


_FLICK = {"dribble_rate": 0.1, "setup_rate": 0.1, "reset_grants_possession": True, "pose_gamma": 0.995}
_SCORE = {"name": "goal", "weight": USUAL_GOAL}  # added only where the bot has none
_CARRY = {"name": "mawkzy", "v2_share": 0.0, "ramp_share": 0.0}  # the ball resting on the roof

# The easier ones first.
GOALS: tuple[Goal, ...] = (
    Goal(
        "shoot",
        "Shoot harder",
        "Extra pay for fast goals, and games that begin in front of an empty net.",
        "hits the ball by itself",
        "Harder shots when you watch it play.",
        (_SCORE, {"name": "goal_speed_bonus", "weight": 40}),
        ((0.10, {"name": "shot"}),),
        "goal_speed_bonus",
    ),
    Goal(
        "save",
        "Make saves",
        "Games that begin with the ball rolling at its own net. The pay is the goal reward itself: a save "
        "keeps the other side from being paid.",
        "hits the ball by itself",
        "Fewer goals against it from slow balls.",
        (_SCORE, {"name": "velocity_ball_to_goal", "weight": 2, "zero_sum": {"team_spirit": 1}}),
        ((0.15, {"name": "save"}),),
        "",  # no reward of its own to show
    ),
    Goal(
        "kickoff",
        "Faster kickoffs",
        "Pay for being nearer the ball than the opponent before the first touch, and for speed flips.",
        "drives to the ball",
        "The time to the first touch gets shorter.",
        (
            {"name": "speed_flip", "weight": 10, "max_per_episode": 3},
            {"name": "kickoff_proximity", "weight": 0.5},
        ),
        ((0.15, {"name": "kickoff"}),),
        "speed_flip",
    ),
    Goal(
        "land",
        "Land on its wheels",
        "Pay for falling with the wheels down, and games that begin tumbling in the air.",
        "",
        "It drives on at once after a jump or a bump. Take it out again before you teach tricks upside down.",
        ({"name": "landing_recovery", "weight": 0.5},),
        ((0.10, {"name": "airborne"}),),
        "landing_recovery",
    ),
    Goal(
        "aerial",
        "Go for aerials",
        "Pay for touches high in the air, and games that begin with a ball hanging above it.",
        "drives to the ball and hits it",
        "Touches in the air, first low ones, then higher. To see them: Show me a play, or watch it.",
        ({"name": "air_touch", "weight": 30},),
        ((0.20, {"name": "aerial_ball"}),),
        "air_touch",
    ),
    Goal(
        "dribble",
        "Dribble on the ground",
        "Pay for each moment the ball rests on its roof, and games that begin with the ball there.",
        "drives to the ball and hits it",
        "It keeps the ball on its roof for a second, then longer. When it carries well, teach it a flick.",
        ({"name": "dribble", "weight": 1},),
        ((0.15, _CARRY),),
        "dribble",
    ),
    Goal(
        "flick",
        "Flick the ball",
        "Pay for a strong flick (the Mawkzy) off a dribble, a little for carrying the ball up to it, and "
        "games that begin in the middle of one.",
        "hits the ball; quicker still if it dribbles",
        "Rare flicks at first, so its share is near 0% for long. Watch that the share grows.",
        ({"name": "mawkzy_flick", "weight": 100, **_FLICK},),
        ((0.20, {"name": "mawkzy"}),),
        "mawkzy_flick",
    ),
    Goal(
        "air_dribble",
        "Air dribble",
        "Pay for several touches in the air in a row and most for the goal after them, and games that "
        "begin with a ball in the air.",
        "hits balls in the air (if not: Go for aerials first)",
        "Two touches in the air in a row, then three.",
        ({"name": "air_dribble", "weight": 10},),
        ((0.20, {"name": "aerial_ball"}),),
        "air_dribble",
    ),
    Goal(
        "pass",
        "Pass to a teammate",
        "Pay for a pass that a teammate reaches, and a small charge for both going for the ball.",
        "hits the ball toward the other goal",
        "More touches by the teammate after its own.",
        (
            {"name": "pass_completed", "weight": 15},
            {"name": "double_commit", "weight": 0.5},
        ),
        (),
        "pass_completed",
        (2, 3),
    ),
    Goal(
        "musty",
        "Musty flick",
        "Pay for each musty (a backflip that hits the ball with the roof), a little for getting into the "
        "pose, and games that begin with the ball on its roof.",
        "dribbles, and jumps with the ball",
        "A hard trick: expect to wait. Its share stays near 0% until the first ones.",
        (
            {"name": "musty_flick", "weight": 200},
            {"name": "musty_pose_shaping", "weight": 30},
        ),
        ((0.15, _CARRY),),
        "musty_flick",
    ),
    Goal(
        "flip_reset",
        "Flip resets",
        "Pay for flying up to a reset, getting it and using it, and games that begin with a ball in the air.",
        "air dribbles, or at least hits high balls (if not: those first)",
        "A hard trick: expect to wait. It can farm resets that go nowhere: press What is it doing for this?",
        ({"name": "flip_reset", "weight": 5},),
        ((0.20, {"name": "aerial_ball"}),),
        "flip_reset",
    ),
)


def by_key(key: str) -> Goal:
    for goal in GOALS:
        if goal.key == key:
            return goal
    raise ValueError("NitroLearn has no such goal to teach")


def taught() -> dict[str, dict[str, Any]]:
    """The settings of its own each goal gives a reward, by the reward's name: the page folds them away."""
    own = {
        r["name"]: {k: v for k, v in r.items() if k not in rewards.SHARED}
        for goal in GOALS
        for r in goal.rewards
    }
    return {name: params for name, params in own.items() if params}


def known(goal: Goal) -> Goal:
    """`goal` with the rewards and starts this NitroLearn has."""
    kinds = rewards.KINDS.keys() | custom_kinds().keys()
    return dataclasses.replace(
        goal,
        rewards=tuple(r for r in goal.rewards if r["name"] in kinds),
        starts=tuple((share, s) for share, s in goal.starts if s["name"] in starts.KINDS),
    )


def offered(team_size: int, has: set[str], begins: set[tuple[str, str]]) -> list[dict[str, Any]]:
    """The goals for a bot of `team_size` that has the rewards `has` and the starts `begins` (`_which`), as
    the page lists them."""
    out = []
    for goal in map(known, GOALS):
        if team_size not in goal.sizes or not goal.rewards:
            continue
        names = [r["name"] for r in goal.rewards]
        out.append(
            {
                "key": goal.key,
                "title": goal.title,
                "about": goal.about,
                "before": goal.before,
                "after": goal.after,
                "shows": goal.shows if goal.shows in names else names[0] if goal.shows else "",
                "had": all(name in has for name in names)
                and all(_which(starts.view(start)) in begins for _, start in goal.starts),
            }
        )
    return out


def goal_scale(entries: list[dict[str, Any]]) -> float:
    """How this bot's weights compare to a mix with its goal at 150, from its goal's own weight; 1 without
    one (or with one that changes over the run)."""
    for entry in entries:
        view = entry["view"]
        if view["name"] == "goal" and view.get("enabled", True) and not view.get("ramp"):
            weight = rewards._number(view.get("weight"))
            if isinstance(weight, int | float) and weight > 0:
                return float(weight) / USUAL_GOAL
    return 1.0


def _round(value: float) -> float:
    return float(f"{value:.2g}")


def with_rewards(
    goal: Goal, entries: list[dict[str, Any]], before: list[dict[str, Any]], amount: str
) -> tuple[list[dict[str, Any]], list[str]]:
    """`entries` (the bot's rewards as the editor keeps them) with the goal's added, and the names added; a
    reward that is there already is left as it is, one switched off is switched on. `before`:
    the rewards of its settings file."""
    scale = goal_scale(entries) * AMOUNTS[amount]
    out = [{**e, "view": dict(e["view"])} for e in entries]
    have = {e["view"]["name"]: e["view"] for e in out}
    added = []
    for reward in goal.rewards:
        if (view := have.get(reward["name"])) is not None:
            if not view.get("enabled", True):
                view["enabled"] = True
                added.append(reward["name"])
            continue
        weight = reward["weight"] if reward is _SCORE else _round(reward["weight"] * scale)
        # One taken out but not applied yet is that one again, not one removed and one added.
        places = {e["from"] for e in out}
        place = next(
            (i for i, v in enumerate(before) if v["name"] == reward["name"] and i not in places), None
        )
        later = (
            i for i, e in enumerate(out) if place is not None and (e["from"] is None or e["from"] > place)
        )
        new = {"from": place, "view": rewards.view({**reward, "weight": weight})}
        out.insert(next(later, len(out)), new)
        added.append(reward["name"])
    return out, added


def with_starts(
    goal: Goal, entries: list[dict[str, Any]], amount: str
) -> tuple[list[dict[str, Any]], list[str]]:
    """`entries` (the bot's starts) with the goal's added so that each gets its share of the games and the
    others keep theirs next to each other; a start that is there already is left as it is."""
    have = {_which(e["view"]) for e in entries}
    new = [(share * AMOUNTS[amount], start) for share, start in goal.starts]
    new = [(share, start) for share, start in new if _which(starts.view(start)) not in have]
    total = sum(w for e in entries if isinstance(w := rewards._number(e["view"].get("weight")), int | float))
    left = 1 - sum(share for share, _ in new)
    if not new or total <= 0:
        return entries, []
    weights = [_round(total * share / left) for share, _ in new]
    fresh = [
        {"from": None, "view": starts.view({**start, "weight": weight})}
        for weight, (_, start) in zip(weights, new, strict=True)
    ]
    return [*entries, *fresh], [start["name"] for _, start in new]


def _which(view: dict[str, Any]) -> tuple[str, str]:
    """What makes two starts the same here: the kind, and which of its moments."""
    return view["name"], str((view.get("params") or {}).get("start", ""))


class Goals:
    """Part of `nitro.dashboard.api.Api`."""

    if TYPE_CHECKING:

        def _folder(self, name: str) -> RunFolder: ...

        def _reward_state(self, folder: RunFolder, name: str) -> dict[str, Any]: ...

        def _start_state(self, folder: RunFolder, name: str) -> dict[str, Any]: ...

        def stage_rewards(self, name: str, entries: list[dict[str, Any]]) -> dict[str, Any]: ...

        def stage_starts(self, name: str, entries: list[dict[str, Any]]) -> dict[str, Any]: ...

    def _now(self, name: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """The bot's rewards and starts as their tabs show them, waiting changes in."""
        folder = self._folder(name)
        return self._reward_state(folder, name)["rewards"], self._start_state(folder, name)["starts"]

    @_safe
    def goals(self, name: str) -> dict[str, Any]:
        """What the bot can be taught with one choice, and which of it it has already."""
        paid, begun = self._now(name)
        size = self._folder(name).load_settings().env.team_size
        has = {e["view"]["name"] for e in paid if e["view"].get("enabled", True)}
        titles = {kind["name"]: kind["title"] for kind in starts.catalog()}
        return {"starts": titles, "goals": offered(size, has, {_which(e["view"]) for e in begun})}

    @_safe
    def teach_more(self, name: str, key: str) -> dict[str, Any]:
        """Doubles the weights of the goal `key`'s own rewards, for a bot that has them already: a change
        waiting for Apply."""
        goal = known(by_key(key))
        own = {reward["name"] for reward in goal.rewards if reward is not _SCORE}
        entries = [{**e, "view": dict(e["view"])} for e in self._now(name)[0]]
        raised = []
        for view in (e["view"] for e in entries):
            weight = rewards._number(view.get("weight"))
            if view["name"] in own and isinstance(weight, int | float) and weight:
                view["weight"] = _round(2 * weight)
                raised.append({"name": view["name"], "was": weight, "weight": view["weight"]})
        if not raised:
            return {"error": "None of its rewards has a weight to raise."}
        staged = self.stage_rewards(name, entries)
        return staged if staged.get("error") else {"title": goal.title, "raised": raised}

    @_safe
    def teach(self, name: str, key: str, amount: str = "normal") -> dict[str, Any]:
        """Adds the rewards and starts of the goal `key` to the bot's, as changes waiting for Apply; says
        which were added, each with its weight or its share of the games."""
        if amount not in AMOUNTS:
            raise ValueError("how much is little, normal or lot")
        goal = known(by_key(key))
        paid, begun = self._now(name)
        folder = self._folder(name)
        before = self._reward_state(folder, name)["original"]
        paid, new_rewards = with_rewards(goal, paid, before, amount)
        shared = {_which(e["view"]): e["share"] for e in begun}
        begun, new_starts = with_starts(goal, begun, amount)
        out: dict[str, Any] = {"title": goal.title, "rewards": [], "starts": [], "less": []}
        if new_rewards:
            staged = self.stage_rewards(name, paid)
            if staged.get("error"):
                return staged
            weights = {e["view"]["name"]: e["view"]["weight"] for e in staged["rewards"]}
            out["rewards"] = [{"name": n, "weight": weights[n]} for n in new_rewards]
        if new_starts:
            staged = self.stage_starts(name, begun)
            if staged.get("error"):
                return staged
            # Practice for other things has fewer games now: said, as it was asked for too.
            out["less"] = [
                {"name": e["view"]["name"], "was": was, "share": e["share"]}
                for e in staged["starts"]
                if (was := shared.get(_which(e["view"]))) and e["view"]["name"] not in ("kickoff", "random")
            ]
            shares = [e["share"] for e in staged["starts"][-len(new_starts) :]]
            out["starts"] = [{"name": n, "share": s} for n, s in zip(new_starts, shares, strict=True)]
        return out
