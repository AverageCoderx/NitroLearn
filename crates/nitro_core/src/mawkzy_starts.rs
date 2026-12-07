//! Mawkzy flick practice starts. A share of games starts from moments recorded part-way into scripted
//! Mawkzy flicks (`data/mawkzy_curriculum.csv.zst`, 13,064 tick-level moments: 2,976 "v2" from half a
//! second of dribbling before the pop, 10,088 "ramp" from a slow dribble speeding up into it); the rest
//! from a plain dribble, the ball resting on the roof. The dribbling car is a random Blue car; the other
//! cars start at rest away from the ball.

use std::f32::consts::FRAC_PI_2;
use std::io::Read;
use std::sync::OnceLock;

use rocketsim::{Mat3A, Vec3A};

use crate::sim::Sim;
use crate::snapshot::{Body, CarMoves};
pub use crate::snapshots::Snapshot;
use crate::snapshots::{Area, parse_csv, place, random_blue_car};

pub struct Pools {
    pub v2: Vec<Snapshot>,
    pub ramp: Vec<Snapshot>,
}

const DATA: &[u8] = include_bytes!("../data/mawkzy_curriculum.csv.zst");
const CAR_REST_Z: f32 = 17.0;
/// Where a recorded snapshot is moved to, and the sideways speed nudge (uu/s) car and ball share.
const AREA: Area = Area {
    x: (-1500.0, 1500.0),
    y: (-3000.0, -1000.0),
};
const NUDGE: f32 = 40.0;

/// The recorded snapshots, read once.
pub fn pools() -> &'static Pools {
    static POOLS: OnceLock<Pools> = OnceLock::new();
    POOLS.get_or_init(|| parse(DATA).expect("the bundled Mawkzy snapshots are valid"))
}

/// The bundled snapshots, unpacked (the CSV in the snapshot format, `crate::snapshots`).
pub fn csv_text() -> String {
    let mut text = String::new();
    zstd::Decoder::new(DATA)
        .and_then(|mut d| d.read_to_string(&mut text))
        .expect("the bundled Mawkzy snapshots unpack");
    text
}

fn parse(compressed: &[u8]) -> Result<Pools, String> {
    let mut text = String::new();
    zstd::Decoder::new(compressed)
        .and_then(|mut d| d.read_to_string(&mut text))
        .map_err(|err| format!("unpacking the Mawkzy snapshots: {err}"))?;
    let mut pools = Pools {
        v2: Vec::new(),
        ramp: Vec::new(),
    };
    for row in parse_csv(&text)? {
        match row.group.as_str() {
            "v2" => pools.v2.push(row.snapshot),
            "ramp" => pools.ramp.push(row.snapshot),
            other => return Err(format!("unknown pool {other:?}")),
        }
    }
    Ok(pools)
}

fn between(rng: &mut fastrand::Rng, low: f32, high: f32) -> f32 {
    low + rng.f32() * (high - low)
}

/// The ball resting on the roof (0-45 uu forward of the car's centre), the car on the floor at 0-1400 uu/s
/// heading within about 57° of the opponent goal.
pub fn dribble(rng: &mut fastrand::Rng) -> Snapshot {
    let rot = Mat3A::from_rotation_z(FRAC_PI_2 + between(rng, -1.0, 1.0));
    let speed = between(rng, 0.0, 1400.0);
    let car = Body {
        pos: Vec3A::new(
            between(rng, -2500.0, 2500.0),
            between(rng, -3500.0, 0.0),
            CAR_REST_Z,
        ),
        rot,
        vel: rot.x_axis * speed,
        ang_vel: Vec3A::ZERO,
    };
    let ball = Body {
        pos: car.pos + rot.z_axis * 133.0 + rot.x_axis * between(rng, 0.0, 45.0),
        vel: car.vel,
        ..Body::RESTING
    };
    Snapshot {
        car,
        boost: between(rng, 30.0, 100.0),
        on_ground: true,
        moves: CarMoves::default(),
        ball,
    }
}

/// A recorded snapshot moved so the car is at a random spot (x -1500..1500, y -3000..-1000), car and ball
/// together, both given the same small speed nudge (±40 uu/s): the ball keeps its place and speed relative
/// to the car exactly.
pub fn moved(snapshot: &Snapshot, rng: &mut fastrand::Rng) -> Snapshot {
    crate::snapshots::moved(snapshot, rng, Some(AREA), NUDGE)
}

/// A start of the mix: a "v2" snapshot with chance `v2_share`, a "ramp" one with `ramp_share`, else a
/// plain dribble.
pub fn draw(rng: &mut fastrand::Rng, v2_share: f32, ramp_share: f32) -> Snapshot {
    let pools = pools();
    let r = rng.f32();
    if r < v2_share {
        moved(&pools.v2[rng.usize(..pools.v2.len())], rng)
    } else if r < v2_share + ramp_share {
        moved(&pools.ramp[rng.usize(..pools.ramp.len())], rng)
    } else {
        dribble(rng)
    }
}

/// Picks a start (`draw`), gives it to a random Blue car and parks the others at rest away from the ball.
pub fn apply(sim: &mut Sim, rng: &mut fastrand::Rng, v2_share: f32, ramp_share: f32) {
    let start = draw(rng, v2_share, ramp_share);
    let dribbler = random_blue_car(sim, rng);
    place(sim, rng, &start, dribbler);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::{GameSnapshot, Team};
    use crate::testing::meshes_loaded;

    #[test]
    fn the_bundled_snapshots_load_into_their_two_pools() {
        let p = pools();
        assert_eq!((p.v2.len(), p.ramp.len()), (2976, 10088));
        let first = p.v2[0];
        assert!(
            first.on_ground && (first.ball.pos - first.car.pos).z > 100.0,
            "{first:?}"
        );
        assert!(
            p.v2.iter().any(|s| s.moves.has_jumped && !s.on_ground),
            "some start mid-move"
        );
        for s in p.v2.iter().chain(&p.ramp) {
            let rot = s.car.rot;
            assert!(
                (rot.determinant() - 1.0).abs() < 1e-3,
                "a rotation: {rot:?}"
            );
        }
    }

    #[test]
    fn a_moved_snapshot_keeps_the_ball_exactly_where_it_was_on_the_car() {
        let mut rng = fastrand::Rng::with_seed(7);
        for s in pools().v2.iter().chain(&pools().ramp).step_by(97) {
            let m = moved(s, &mut rng);
            assert!((m.ball.pos - m.car.pos - (s.ball.pos - s.car.pos)).length() < 1e-2);
            assert!((m.ball.vel - m.car.vel - (s.ball.vel - s.car.vel)).length() < 1e-3);
            assert!((-1500.0..=1500.0).contains(&m.car.pos.x));
            assert!((-3000.0..=-1000.0).contains(&m.car.pos.y));
            assert_eq!(
                (m.car.rot, m.car.pos.z, m.moves),
                (s.car.rot, s.car.pos.z, s.moves)
            );
        }
        let d = dribble(&mut rng);
        let on_roof = d.car.rot.transpose() * (d.ball.pos - d.car.pos);
        assert!((on_roof.z - 133.0).abs() < 1e-3 && (0.0..=45.0).contains(&on_roof.x));
        assert_eq!(d.ball.vel, d.car.vel);
    }

    #[test]
    fn in_a_game_a_blue_car_gets_the_start_with_its_jump_state_and_the_rest_wait_away() {
        if !meshes_loaded() {
            return;
        }
        for seed in 0..40 {
            let mut sim = Sim::new(2, true, seed);
            let mut rng = fastrand::Rng::with_seed(seed);
            sim.reset_to_kickoff(seed);
            apply(&mut sim, &mut rng, 1.0, 0.0); // a "v2" snapshot every time
            let mut snap = GameSnapshot::default();
            sim.read(&mut snap);
            let near: Vec<usize> = (0..4)
                .filter(|&c| snap.cars[c].body.pos.distance(snap.ball.pos) < 400.0)
                .collect();
            assert_eq!(near.len(), 1, "one car has the ball: {near:?}");
            let car = &snap.cars[near[0]];
            assert_eq!(car.team, Team::Blue);
            let relative = car.body.rot.transpose() * (snap.ball.pos - car.body.pos);
            let matches = pools().v2.iter().any(|s| {
                (s.car.rot.transpose() * (s.ball.pos - s.car.pos) - relative).length() < 0.05
                    && s.moves.has_jumped == car.has_jumped
            });
            assert!(matches, "the ball sits as recorded, the jump state with it");
            for (c, other) in snap.cars.iter().enumerate() {
                if c != near[0] {
                    assert!(other.on_ground && other.body.pos.distance(snap.ball.pos) > 250.0);
                }
            }
        }
    }
}
