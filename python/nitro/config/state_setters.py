"""The ways an episode can start ("state setters").

Each `[[state_setters]]` block picks one by `name` and gives it a `weight`. When an episode starts, one
setter is picked at random in proportion to the weights. Example: kickoffs half the time, random
situations the other half:

    [[state_setters]]
    name = "kickoff"
    weight = 1

    [[state_setters]]
    name = "random"
    weight = 1

If you list no `[[state_setters]]`, every episode starts with a normal kickoff.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

from nitro.config.loader import setting


@dataclass(frozen=True)
class _StateSetter:
    # True: every car is drawn the same way. False: the first or a Blue car gets a scripted start and the rest
    # wait parked, so one side is favoured: Blue (the learner in self-play) mostly, Orange in save.
    # No default: each setter says.
    even_start: ClassVar[bool]
    weight: float = setting(1.0, "How often this setter is picked, compared with the others.", minimum=0.0)


@dataclass(frozen=True)
class Kickoff(_StateSetter):
    """A normal kickoff from one of the real kickoff spots."""

    even_start: ClassVar[bool] = True
    name: Literal["kickoff"] = "kickoff"
    fuzz_uu: float = setting(
        0.0,
        "Moves each car by up to this many units in a random direction, so kickoffs vary a little "
        "(a car is about 120 units long). 0 = exact kickoff spots.",
        minimum=0.0,
        maximum=300.0,
    )


@dataclass(frozen=True)
class RandomState(_StateSetter):
    """Ball and cars anywhere on the field with random speeds, directions and boost."""

    even_start: ClassVar[bool] = True
    name: Literal["random"] = "random"
    max_ball_speed: float = setting(
        2000.0,
        "Fastest the ball may start, in units per second (its top speed is 6000).",
        minimum=0.0,
        maximum=6000.0,
    )
    ground_chance: float = setting(
        0.5,
        "Chance that each car starts on its wheels on the floor instead of in the air.",
        minimum=0.0,
        maximum=1.0,
    )


@dataclass(frozen=True)
class BallTouch(_StateSetter):
    """Practice: the ball at rest on the floor and the car at rest on its wheels some distance away,
    facing a random direction. Used by the ball-touch task."""

    even_start: ClassVar[bool] = True
    name: Literal["ball_touch"] = "ball_touch"
    min_distance_uu: float = setting(
        1000.0, "Closest the car may start to the ball, in units.", minimum=250.0, maximum=4000.0
    )
    max_distance_uu: float = setting(
        3000.0,
        "Farthest the car may start from the ball, in units (at most 4000, so there is always room).",
        minimum=250.0,
        maximum=4000.0,
    )

    def problems(self) -> list[tuple[str, str]]:
        if self.max_distance_uu < self.min_distance_uu:
            return [("max_distance_uu", f"must be at least min_distance_uu ({self.min_distance_uu})")]
        return []


@dataclass(frozen=True)
class Airborne(_StateSetter):
    """Practice: the car in the air, turned and spinning at random, with the ball at rest on the floor,
    anywhere on the field or, with a ball distance, that far from the ball. Used by the airborne-recovery
    task."""

    even_start: ClassVar[bool] = True
    name: Literal["airborne"] = "airborne"
    min_height_uu: float = setting(
        300.0, "Lowest the car may start above the floor, in units.", minimum=100.0, maximum=1800.0
    )
    max_height_uu: float = setting(
        1200.0, "Highest the car may start above the floor, in units.", minimum=100.0, maximum=1800.0
    )
    min_ball_distance_uu: float = setting(
        0.0,
        "With max_ball_distance_uu: the closest the car may start to the ball along the floor, in units.",
        minimum=0.0,
        maximum=4000.0,
    )
    max_ball_distance_uu: float = setting(
        0.0,
        "The farthest the car may start from the ball along the floor, in units (at most 4000); 0 = "
        "anywhere on the field.",
        minimum=0.0,
        maximum=4000.0,
    )

    def problems(self) -> list[tuple[str, str]]:
        found = []
        if self.max_height_uu < self.min_height_uu:
            found.append(("max_height_uu", f"must be at least min_height_uu ({self.min_height_uu})"))
        if self.max_ball_distance_uu > 0 and self.min_ball_distance_uu < 250:
            found.append(("min_ball_distance_uu", "must be at least 250 with a max_ball_distance_uu"))
        if 0 < self.max_ball_distance_uu < self.min_ball_distance_uu:
            found.append(
                (
                    "max_ball_distance_uu",
                    f"must be at least min_ball_distance_uu ({self.min_ball_distance_uu})",
                )
            )
        if self.max_ball_distance_uu == 0 and self.min_ball_distance_uu > 0:
            found.append(("max_ball_distance_uu", "must be set (above 0) with a min_ball_distance_uu"))
        return found


@dataclass(frozen=True)
class BoostPickup(_StateSetter):
    """Practice: the car at rest on its wheels somewhere on the field with no boost, every boost pad
    available. Used by the boost-pickup task."""

    even_start: ClassVar[bool] = True
    name: Literal["boost_pickup"] = "boost_pickup"


@dataclass(frozen=True)
class Shot(_StateSetter):
    """Practice: an empty-net shot. The ball at rest in front of the goal the car attacks, the car a short
    way behind it facing the ball. Used by the shot task."""

    even_start: ClassVar[bool] = False
    name: Literal["shot"] = "shot"
    min_distance_uu: float = setting(
        1500.0, "Closest the ball may start to the goal line, in units.", minimum=500.0, maximum=4500.0
    )
    max_distance_uu: float = setting(
        3500.0, "Farthest the ball may start from the goal line, in units.", minimum=500.0, maximum=4500.0
    )
    car_distance_uu: float = setting(
        1000.0, "How far behind the ball the car starts, in units.", minimum=250.0, maximum=2500.0
    )

    def problems(self) -> list[tuple[str, str]]:
        if self.max_distance_uu < self.min_distance_uu:
            return [("max_distance_uu", f"must be at least min_distance_uu ({self.min_distance_uu})")]
        return []


@dataclass(frozen=True)
class Save(_StateSetter):
    """Practice: a save. The ball rolls from the car's own half toward its goal; the car waits in the goal
    facing the field. Used by the save task."""

    even_start: ClassVar[bool] = False
    name: Literal["save"] = "save"
    min_speed: float = setting(
        1200.0,
        "Slowest the ball may roll toward the goal, in units per second.",
        minimum=200.0,
        maximum=4000.0,
    )
    max_speed: float = setting(
        2200.0,
        "Fastest the ball may roll toward the goal, in units per second.",
        minimum=200.0,
        maximum=4000.0,
    )

    def problems(self) -> list[tuple[str, str]]:
        if self.max_speed < self.min_speed:
            return [("max_speed", f"must be at least min_speed ({self.min_speed})")]
        return []


@dataclass(frozen=True)
class AerialBall(_StateSetter):
    """Practice: an aerial. The ball hangs or rises in the air some way off; the car waits on its wheels
    with a full tank, facing it. Used by the aerial-touch task."""

    even_start: ClassVar[bool] = False
    name: Literal["aerial_ball"] = "aerial_ball"
    min_height_uu: float = setting(
        400.0, "Lowest the ball may start above the floor, in units.", minimum=300.0, maximum=1800.0
    )
    max_height_uu: float = setting(
        1000.0, "Highest the ball may start above the floor, in units.", minimum=300.0, maximum=1800.0
    )
    max_ball_speed: float = setting(
        500.0,
        "Fastest the ball may be thrown, in units per second (mostly upward, so it hangs a moment).",
        minimum=0.0,
        maximum=2000.0,
    )

    def problems(self) -> list[tuple[str, str]]:
        if self.max_height_uu < self.min_height_uu:
            return [("max_height_uu", f"must be at least min_height_uu ({self.min_height_uu})")]
        return []


@dataclass(frozen=True)
class FiftyFifty(_StateSetter):
    """Practice: a 50/50. The ball at rest on the floor between the first Blue and the first Orange
    car, both at rest facing it, the same distance away and with the same boost, so neither is nearer.
    Needs an opponent (env.opponents = true). Used by the 50/50 drill."""

    even_start: ClassVar[bool] = True  # Blue and Orange mirrored, neither nearer
    name: Literal["fifty_fifty"] = "fifty_fifty"
    min_distance_uu: float = setting(
        1000.0, "Closest each car may start to the ball, in units.", minimum=250.0, maximum=3000.0
    )
    max_distance_uu: float = setting(
        2000.0, "Farthest each car may start from the ball, in units.", minimum=250.0, maximum=3000.0
    )

    def problems(self) -> list[tuple[str, str]]:
        if self.max_distance_uu < self.min_distance_uu:
            return [("max_distance_uu", f"must be at least min_distance_uu ({self.min_distance_uu})")]
        return []


@dataclass(frozen=True)
class OpponentCarry(_StateSetter):
    """Practice: carrying the opponent's car on the roof. The first Orange car rests on the first Blue car's
    roof, both moving the same way (roof_share of the time), or falls from 120-450 units up, 150-700 units
    beside it; the ball rolls loose at least 1200 units away. Pairs with the opponent_carry reward. Needs an
    opponent (env.opponents = true)."""

    even_start: ClassVar[bool] = False
    name: Literal["opponent_carry"] = "opponent_carry"
    roof_share: float = setting(
        0.7,
        "Share of these starts with the opponent already on the roof (the rest fall beside it).",
        minimum=0.0,
        maximum=1.0,
    )
    max_speed: float = setting(
        800.0,
        "Fastest the two cars may start moving together, in units per second.",
        minimum=0.0,
        maximum=2300.0,
    )


@dataclass(frozen=True)
class WallRead(_StateSetter):
    """Practice: reading a ball off a side wall. The ball rolls or bounces toward a side wall from
    600-1500 units off it, so it climbs the wall or comes back off it; the car waits at rest on the field
    side 1500-3000 units away, facing it. Used by the wall-read drill."""

    even_start: ClassVar[bool] = False  # the drill's start goes to the first car
    name: Literal["wall_read"] = "wall_read"
    min_speed: float = setting(
        1000.0,
        "Slowest the ball may move toward the wall, in units per second.",
        minimum=300.0,
        maximum=3000.0,
    )
    max_speed: float = setting(
        2000.0,
        "Fastest the ball may move toward the wall, in units per second.",
        minimum=300.0,
        maximum=3000.0,
    )

    def problems(self) -> list[tuple[str, str]]:
        if self.max_speed < self.min_speed:
            return [("max_speed", f"must be at least min_speed ({self.min_speed})")]
        return []


@dataclass(frozen=True)
class Replay(_StateSetter):
    """A real situation: a moment from a recording of a real match (the five recordings RocketSim ships, 25
    minutes of 1v1, 2v2 and 3v3 play by top players and bots, or recordings made from your own replays).
    From each team the cars nearest the ball stand in for the game's teams; half the moments
    are turned around so both ends of the field are used alike. Jump and flip state is not carried over."""

    even_start: ClassVar[bool] = True
    name: Literal["replay"] = "replay"
    files: tuple[Path, ...] = setting(
        (),
        "Recording files (.rlpr or .rlpr.zst), with * and ? wildcards, relative to this settings file; e.g. "
        '["recordings/*.rlpr"].',
    )
    bundled: bool = setting(
        False,
        "Also use the five recordings RocketSim ships (119 MB, downloaded once the first time a run needs "
        "them, or ahead with `nitro fetch-recordings`). A recording with too few cars per team for your game "
        "is left out (the 1v1 one in a 2v2 run).",
    )
    air_bias: float = setting(
        0.0,
        "Prefer moments with the ball or a car high up: a moment's chance is 1 + air_bias x (its height / "
        "the ceiling height). 0 = every moment alike; 10 = a ceiling-high moment is drawn 11 times as often.",
        minimum=0.0,
        maximum=10.0,
    )

    def problems(self) -> list[tuple[str, str]]:
        from nitro.recordings import missing_replay_files

        missing = missing_replay_files(self)
        return [("files", missing)] if missing else []


@dataclass(frozen=True)
class Snapshots(_StateSetter):
    """Practice starts: moments saved from watched games (the match viewer's Practice panel, or
    `nitro practice`), one car and the ball, with the car's jump and flip state, in a CSV. Each game starts
    from one moment drawn at random, given to a Blue car exactly as saved; any other car waits at rest away
    from the ball."""

    even_start: ClassVar[bool] = False  # the moment goes to one Blue car
    name: Literal["snapshots"] = "snapshots"
    file: Path = setting(Path(), 'The CSV, relative to this settings file; e.g. "practice_starts.csv".')

    def problems(self) -> list[tuple[str, str]]:
        return [] if self.file.is_file() else [("file", f"no such file: {self.file}")]


@dataclass(frozen=True)
class Mawkzy(_StateSetter):
    """Practice for the Mawkzy flick (a reverse diagonal flick off a hood dribble). A share of games starts
    part-way into a recorded Mawkzy: "v2" moments (from half a second of dribbling before the pop) or "ramp"
    moments (a slow dribble speeding up into it), 13,064 in all, with the car's jump and flip state as
    recorded. The rest start from a plain dribble: the ball resting on the roof, the car on the floor at up
    to 1,400 units per second heading roughly at the opponent goal. A recorded moment is moved to a random
    spot in Blue's half with the ball and car moved together, so the ball stays exactly where it was on the
    car. One Blue car gets the start; any other car waits at rest away from the ball."""

    even_start: ClassVar[bool] = False
    name: Literal["mawkzy"] = "mawkzy"
    v2_share: float = setting(
        0.30,
        'Share of these starts taken from the "v2" moments, part-way into the flick. Lower it over '
        "training to move toward plain dribbles.",
        minimum=0.0,
        maximum=1.0,
    )
    ramp_share: float = setting(
        0.35,
        'Share taken from the "ramp" moments, a slow dribble speeding up into the flick. The rest are '
        "plain dribbles.",
        minimum=0.0,
        maximum=1.0,
    )

    def problems(self) -> list[tuple[str, str]]:
        if self.v2_share + self.ramp_share > 1.0 + 1e-9:
            return [("ramp_share", f"v2_share + ramp_share must be at most 1 (v2_share is {self.v2_share})")]
        return []


def metrics_label(setter: StateSetter) -> str:
    """The setter's name in the per-start columns of metrics.csv."""
    return setter.name


StateSetter = (
    Kickoff
    | RandomState
    | BallTouch
    | Airborne
    | BoostPickup
    | Shot
    | Save
    | AerialBall
    | FiftyFifty
    | OpponentCarry
    | WallRead
    | Replay
    | Snapshots
    | Mawkzy
)

DEFAULT_STATE_SETTERS: tuple[StateSetter, ...] = (Kickoff(),)
