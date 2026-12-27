"""Help with choosing settings: what a setting does nothing without (`NEEDS`), what happens when it goes up or
down (`EFFECTS`), and which settings a wish of the user's comes down to (`GOALS`, the "What do you want?" page
of the Settings tab). Only advice: nothing changes until the user presses a button and then Apply.

tests/test_dashboard_setting_help.py checks that every path named here exists and every value offered fits."""

from __future__ import annotations

import functools
from typing import Any

CARD = "card"  # a condition of its own: training on this PC uses a graphics card

_ON = None  # the parent holds anything but off, 0, "" or an empty list
_ATTENTION = ("attention", "attention_communication", "transformer")

# Each condition: the setting it is about, the values that switch the others on (None = anything but off), and
# the settings that do nothing otherwise ("name." a whole section but its switch).
_RULES: tuple[tuple[str, tuple[Any, ...] | None, tuple[str, ...]], ...] = (
    ("selfplay.enabled", _ON, ("selfplay.",)),
    ("exploiters.enabled", _ON, ("exploiters.",)),
    ("strength.anchors", _ON, ("strength.",)),
    (
        "opponents.games",
        _ON,
        tuple(
            f"opponents.{name}" for name in ("answer_ms", "ticks_per_packet", "one_thread", "start_seconds")
        ),
    ),
    ("opponents.my_bots", _ON, ("opponents.my_bots_share",)),
    ("selector.specialists", _ON, ("selector.",)),
    ("wandb.enabled", _ON, ("wandb.",)),
    ("replay_mix.enabled", _ON, ("replay_mix.",)),
    (
        "selector.train_models",
        _ON,
        tuple(
            f"selector.{name}"
            for name in (
                *("model_lr", "model_pull", "models_start_after", "models_ramp_steps"),
                *("train_schedule", "alternate_iterations"),
            )
        ),
    ),
    ("selector.train_schedule", ("alternate",), ("selector.alternate_iterations",)),
    ("selector.min_share", _ON, ("selector.share_bonus_rate",)),
    ("selector.goal_heads", _ON, ("selector.goal_head_seconds",)),
    ("env.team_sizes", _ON, ("env.team_size_shares",)),
    ("env.obs_team_size", _ON, ("env.shuffle_slots",)),
    ("ppo.goal_critic_weight", _ON, ("ppo.goal_critic_half_life",)),
    ("ppo.vdag_beta", _ON, ("ppo.vdag_",)),
    ("ppo.entropy_target", _ON, ("ppo.entropy_target_",)),
    ("ppo.optimizer", ("muon",), ("ppo.muon_",)),
    (
        "model.encoder",
        _ATTENTION,
        ("ppo.encoder_lr_scale", "model.attention_skip", "model.lean_attention"),
    ),
    (
        "model.encoder",
        ("attention", "attention_communication"),
        ("model.attention_width", "model.attention_blocks", "model.attention_heads"),
    ),
    ("model.encoder", ("attention",), ("model.attention_fast",)),
    ("model.encoder", ("transformer",), ("model.small_attention", "model.transformer_")),
    ("run.cards", tuple(range(2, 65)), ("run.cards_",)),
    ("run.skills_every", _ON, ("run.skills_games",)),
    ("run.auto_restart", _ON, ("run.auto_restart_limit",)),
    ("run.precision", ("fp16",), ("run.fp16_sums",)),
    (
        CARD,
        _ON,
        (
            *("env.concurrent_passes", "env.card_starts_games", "env.pipelined_inference"),
            *("ppo.graphed_steps", "model.fused_norm", "run.cards"),
        ),
    ),
)

# What happens when a setting goes up, and when it goes down, in a few words each. Only where up and down mean
# something to a person choosing.
EFFECTS: dict[str, tuple[str, str]] = {
    "ppo.policy_lr": (
        "Learns faster. Too high and it forgets what it could do.",
        "Learns slower and steadier. Good for a bot that already plays well.",
    ),
    "ppo.value_lr": (
        "The judge catches up faster after new rewards, but guesses less steadily.",
        "Steadier guesses, slower to follow new rewards.",
    ),
    "ppo.entropy": (
        "Tries more different things. Too high and it plays randomly.",
        "Plays what it knows, more precisely. Too low and it stops finding new things.",
    ),
    "ppo.steps_per_iteration": (
        "Fewer, steadier updates. Needs more memory.",
        "More updates from less play each: quicker, but rougher.",
    ),
    "ppo.epochs": (
        "Learns more from the same play, but each round takes longer and moves the bot further.",
        "Faster rounds that take less from the play.",
    ),
    "ppo.minibatches": (
        "More, smaller learning steps, less card memory.",
        "Fewer, larger learning steps, more card memory.",
    ),
    "ppo.discount_half_life": (
        "Plans further ahead: a touch now for a goal later. Harder to learn.",
        "Cares about what happens right now. Easier to learn, but short-sighted.",
    ),
    "ppo.gae_lambda": (
        "Trusts what really happened more. Less biased, noisier.",
        "Trusts the judge's guess more. Steadier, but wrong when the guess is.",
    ),
    "ppo.clip_range": ("Bigger changes in one update.", "Smaller, safer changes in one update."),
    "ppo.reward_clip": (
        "Rare big rewards such as a goal keep more of their size.",
        "Big rewards are cut more, so one lucky moment counts less.",
    ),
    "env.num_arenas": (
        "More steps a second, until the processor or the memory is full.",
        "Less memory and a freer PC, fewer steps a second.",
    ),
    "env.tick_skip": (
        "Decides less often: learns basics sooner, fine control gets harder.",
        "Decides more often: finer control, but more decisions to learn from in the same play.",
    ),
    "env.action_delay": (
        "Reacts later, as a slow PC would make it in a real match.",
        "Reacts sooner. The bot program must keep up in the real match.",
    ),
    "env.threads": (
        "Plays the games faster, until every core is busy and the PC feels slow.",
        "Leaves the PC free for other things. Training gets slower.",
    ),
    "terminals.no_touch_seconds": (
        "More time to come back to a far ball, more time wasted when nothing happens.",
        "Boring games end sooner, but slow plays are cut off.",
    ),
    "terminals.max_episode_seconds": (
        "Longer games, more of the same situation.",
        "More fresh starts, but long plays are cut off.",
    ),
    "model.policy": (
        "A bigger brain can learn more, and trains slower.",
        "Trains faster, but there is a limit to what fits in.",
    ),
    "model.value": (
        "The judge can tell moments apart better, and trains slower.",
        "Trains faster, but judges more roughly.",
    ),
    "selfplay.past_share": (
        "Forgets less of how to beat its older selves, learns less against its newest.",
        "Learns more against its newest self, and may forget the older ways to win.",
    ),
    "selfplay.snapshot_steps": (
        "Past versions further apart, so more different from each other.",
        "More past versions that play almost alike.",
    ),
    "selfplay.active_opponents": (
        "More different opponents at a time, and slower training.",
        "Fewer different opponents, and faster training.",
    ),
    "replay_mix.share": (
        "Plays more like the players in the replays, learns less from its own games.",
        "Learns more from its own games.",
    ),
    "exploiters.share": (
        "More games against the copies that found its weak spots.",
        "More games against itself.",
    ),
    "run.checkpoint_minutes": (
        "Loses more when the PC crashes, spends less time saving.",
        "Loses less when the PC crashes. Every save starts the games afresh.",
    ),
    "run.keep_checkpoints": (
        "More saves to go back to, more disk used.",
        "Less disk used. Older saves are deleted for good.",
    ),
    "run.milestone_steps": (
        "Fewer old saves kept for good, less disk.",
        "More old saves kept for good, more disk.",
    ),
}


def _do(path: str, why: str, *, times: float = 0, to: Any = None) -> dict[str, Any]:
    """One suggestion: the setting, why, and its value: `times` the one it has, or `to`."""
    return {"path": path, "why": why, "times": times, "to": to}


# A wish, what to know first, the settings it comes down to (the likeliest first), and another place in the
# app that helps more ("tab", or "act" for a button's action, with its label). `words`: how people type it.
GOALS: tuple[dict[str, Any], ...] = (
    {
        "id": "steady",
        "title": "It got worse, or goes up and down",
        "words": "worse forgets forgot forgetting unstable unsteady jumps collapse collapsed drops regress",
        "about": "Usually its updates are too big. Go back to a good save first (Overview, Saves), then "
        "change one of these.",
        "do": (
            _do("ppo.policy_lr", "Halve the size of its learning steps.", times=0.5),
            _do("ppo.steps_per_iteration", "Judge each update from twice as much play.", times=2),
            _do("selfplay.enabled", "Let it also play its past versions. Not proven to help.", to=True),
        ),
        "tab": "overview",
        "go": "Open the saves",
    },
    {
        "id": "stuck",
        "title": "It stopped getting better",
        "words": "stuck plateau stopped improving no progress stagnates same level overfit overfitting",
        "about": "Look at what it is paid for first: once a reward is easy to collect, the bot has no reason "
        "to change. The Coach reads this bot's own numbers.",
        "do": (
            _do("ppo.entropy", "Give it more reason to try other things.", times=1.4),
            _do("ppo.policy_lr", "A bot that plays well often needs smaller steps.", times=0.5),
            _do("ppo.discount_half_life", "Let it look further ahead.", times=1.5),
        ),
        "tab": "coach",
        "go": "Open the Coach",
    },
    {
        "id": "slow-learner",
        "title": "It learns too slowly",
        "words": "learn learns learning faster slowly forever long days",
        "about": "Hours are normal for the first touches, days for goals, weeks for more. More steps a "
        "second helps most: see My training runs too slowly.",
        "do": (
            _do("ppo.policy_lr", "Bigger learning steps. Undo it if the charts start to jump.", times=1.5),
            _do("ppo.entropy", "Less trying around, more of what works.", times=0.7),
        ),
        "tab": "rewards",
        "go": "Look at its rewards",
    },
    {
        "id": "faster",
        "title": "My training runs too slowly",
        "words": "steps second sps slow speed performance faster training train fast runs",
        "about": "More games at once fill the processor better. Try it, look at the speed for a few minutes, "
        "and take it back if it did not rise.",
        "do": (
            _do("env.num_arenas", "Twice as many games at once.", times=2),
            _do("run.precision", "Half precision is faster with large networks.", to="fp16"),
        ),
        "tab": "",
        "go": "",
    },
    {
        "id": "random",
        "title": "It plays shaky and randomly",
        "words": "random shaky twitchy jitter jittery imprecise clumsy temperature noisy",
        "about": "While it trains it tries things on purpose, so it plays worse there than in a match.",
        "do": (
            _do("ppo.entropy", "Less reward for trying random things.", times=0.6),
            _do("ppo.policy_lr", "Smaller steps polish what it can do.", times=0.5),
        ),
        "tab": "",
        "go": "",
    },
    {
        "id": "same",
        "title": "It always does the same thing",
        "words": "same thing boring explore exploration variety stops moving stands still curiosity",
        "about": "Often one reward pays for it: the Rewards tab shows which one pays most.",
        "do": (_do("ppo.entropy", "More reward for trying other things.", times=1.5),),
        "tab": "rewards",
        "go": "See what pays it",
    },
    {
        "id": "ahead",
        "title": "It should think further ahead",
        "words": "plan ahead farther future positioning rotate rotation patience passing",
        "about": "",
        "do": (_do("ppo.discount_half_life", "Rewards further away count more.", times=1.5),),
        "tab": "",
        "go": "",
    },
    {
        "id": "react",
        "title": "It should react faster and steer finer",
        "words": "reaction react reflexes finer control precise tick skip decisions",
        "about": "A bot that has trained for long has to get used to it again. A new bot is better for this.",
        "do": (_do("env.tick_skip", "Twice as many decisions a second.", times=0.5),),
        "tab": "",
        "go": "",
    },
    {
        "id": "memory",
        "title": "My PC or graphics card runs out of memory",
        "words": "out of memory oom vram ram memory full crash cuda",
        "about": "Start with the first. A smaller network needs a new bot.",
        "do": (
            _do("env.num_arenas", "Half as many games at once.", times=0.5),
            _do("ppo.microbatch", "Work out each learning step in smaller parts. Learns the same.", to=4096),
            _do("ppo.steps_per_iteration", "Collect less play before each update.", times=0.5),
        ),
        "tab": "",
        "go": "",
    },
    {
        "id": "busy",
        "title": "My PC is slow or loud while it trains",
        "words": "lag laggy loud hot heat fan fans noise busy cpu 100 use my pc gaming while training",
        "about": "Training takes all the PC has. Leave some of it free and it trains slower.",
        "do": (
            _do("env.threads", "Use only four of the processor's threads for the games.", to=4),
            _do("env.num_arenas", "Half as many games at once.", times=0.5),
        ),
        "tab": "",
        "go": "",
    },
    {
        "id": "disk",
        "title": "Its saves fill my disk",
        "words": "disk full space storage gb saves too big",
        "about": "Saves deleted this way are gone for good.",
        "do": (
            _do("run.keep_checkpoints", "Keep only the three newest saves.", to=3),
            _do("run.milestone_steps", "Keep one old save per 5 billion steps.", to=5_000_000_000),
        ),
        "tab": "",
        "go": "",
    },
    {
        "id": "safe",
        "title": "It should train all night without me",
        "words": "overnight night sleep crash restart alone unattended away power",
        "about": "App settings has a switch that keeps this PC awake while a bot trains.",
        "do": (
            _do("run.auto_restart", "Start again by itself after a crash.", to=True),
            _do("run.checkpoint_minutes", "Save every 10 minutes, so a crash loses little.", to=10),
        ),
        "tab": "",
        "go": "",
    },
    {
        "id": "bigger",
        "title": "I want a bigger brain",
        "words": "bigger brain larger network smarter layers neurons grow size",
        "about": "Fixed once a bot has saves. Tools has Change the network's size: a wider copy that plays "
        "the same and can learn more.",
        "do": (_do("model.policy", "Before its first start: the layers of the part that plays.", to=None),),
        "tab": "tools",
        "go": "Open Tools",
    },
)


@functools.cache
def needs() -> dict[str, list[dict[str, Any]]]:
    """What each setting does nothing without: its path -> conditions {"path" (or `CARD`), "values" (None =
    anything but off)}, all of which have to hold."""
    from nitro.dashboard import layout

    found: dict[str, list[dict[str, Any]]] = {}
    for parent, allowed, children in _RULES:
        for child in children:
            for path in layout.SETTINGS:
                whole = child.endswith((".", "_"))
                if path != parent and (path == child or (whole and path.startswith(child))):
                    values = None if allowed is None else list(allowed)
                    found.setdefault(path, []).append({"path": parent, "values": values})
    return found


def goals() -> list[dict[str, Any]]:
    return [{**goal, "do": list(goal["do"])} for goal in GOALS]
