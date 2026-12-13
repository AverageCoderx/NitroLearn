//! Opponent-carry starts (`[[state_setters]] name = "opponent_carry"`): the first Orange car resting on the
//! first Blue car's roof, or falling just above and beside it, with the ball loose elsewhere on the field.
//!
//! RocketSim facts the starts rely on (`tests::a_car_rests_on_a_roof_and_its_tires_hold_it_to_the_field`): a
//! car upright on another's roof rests with its origin 58 uu above the lower car's (lined up; turned across
//! it, 48-58 uu and off centre) and, lined up, reports `on_ground`
//! (its wheels touch the roof); its tire forces act against the field, not the roof, so it stays where it is
//! (or drives where it likes) while the car below moves. Carrying it means keeping the roof under it.

use std::f32::consts::PI;

use rocketsim::{Mat3A, Vec3A};

use crate::setters::{PLACEMENT_ATTEMPTS, in_field, park_the_rest, random_field_point};
use crate::sim::Sim;
use crate::snapshot::Body;

/// The upper car's origin above the lower car's when it rests upright on the roof (measured, uu).
pub const ROOF_LIFT: f32 = 58.0;
const CAR_REST_Z: f32 = 17.0;
const BALL_RADIUS: f32 = 92.75;
/// The ball starts at least this far from both cars (uu).
const BALL_CLEARANCE: f32 = 1200.0;

fn sym(rng: &mut fastrand::Rng) -> f32 {
    rng.f32() * 2.0 - 1.0
}

/// One opponent-carry start: with chance `roof_share` the opponent rests on the roof, moving with the
/// carrier at up to `max_speed` uu/s; otherwise it falls from 120-450 uu, 150-700 uu beside the carrier.
pub fn apply(sim: &mut Sim, rng: &mut fastrand::Rng, roof_share: f32, max_speed: f32) {
    for _ in 0..PLACEMENT_ATTEMPTS {
        let spot = random_field_point(rng, CAR_REST_Z, CAR_REST_Z);
        let heading = sym(rng) * PI;
        let rot = Mat3A::from_rotation_z(heading);
        let vel = rot.x_axis * (rng.f32() * max_speed);
        let carrier = Body {
            pos: spot,
            rot,
            vel,
            ..Body::RESTING
        };
        let (upper, upper_on_ground) = if rng.f32() < roof_share {
            // Mostly facing the carrier's way; a third of the time any way round.
            let turn = if rng.f32() < 1.0 / 3.0 {
                sym(rng) * PI
            } else {
                sym(rng) * 0.5
            };
            let offset = rot * Vec3A::new(sym(rng) * 15.0, sym(rng) * 15.0, ROOF_LIFT);
            let body = Body {
                pos: spot + offset,
                rot: Mat3A::from_rotation_z(heading + turn),
                vel,
                ..Body::RESTING
            };
            (body, true)
        } else {
            let angle = sym(rng) * PI;
            let reach = 150.0 + rng.f32() * 550.0;
            let height = 120.0 + rng.f32() * 330.0;
            let pos = spot + Vec3A::new(angle.cos() * reach, angle.sin() * reach, height);
            let drift = Vec3A::new(sym(rng), sym(rng), 0.0) * 300.0;
            let body = Body {
                pos,
                rot: Mat3A::from_rotation_z(sym(rng) * PI),
                vel: drift + Vec3A::new(0.0, 0.0, -200.0 + rng.f32() * 400.0),
                ..Body::RESTING
            };
            (body, false)
        };
        if !(in_field(spot) && in_field(upper.pos)) {
            continue;
        }
        let ball_pos = (0..PLACEMENT_ATTEMPTS)
            .map(|_| random_field_point(rng, BALL_RADIUS, BALL_RADIUS))
            .find(|p| p.distance(spot) > BALL_CLEARANCE && p.distance(upper.pos) > BALL_CLEARANCE);
        let Some(ball_pos) = ball_pos else {
            continue;
        };
        let ball = Body {
            pos: ball_pos,
            vel: Vec3A::new(sym(rng), sym(rng), 0.0) * 500.0,
            ..Body::RESTING
        };
        let mut cars = vec![
            (carrier, rng.f32() * 100.0, true),
            (upper, rng.f32() * 100.0, upper_on_ground),
        ];
        park_the_rest(sim, rng, ball.pos, &mut cars);
        sim.place(ball, &cars);
        return;
    }
    panic!("no room for an opponent_carry start");
}

#[cfg(test)]
mod tests {
    use rocketsim::{Mat3A, Vec3A};

    use super::*;
    use crate::snapshot::{Controls, GameSnapshot, StepEvents};
    use crate::testing::meshes_loaded;

    /// The opponent's position in the carrier's frame.
    fn relative(snap: &GameSnapshot) -> Vec3A {
        let (a, b) = (&snap.cars[0].body, &snap.cars[1].body);
        a.rot.transpose() * (b.pos - a.pos)
    }

    fn run(sim: &mut Sim, ticks: u32) -> GameSnapshot {
        let mut events = StepEvents::default();
        let mut snap = GameSnapshot::default();
        for _ in 0..ticks {
            events.clear(sim.num_cars());
            sim.step(1, &mut events);
        }
        sim.read(&mut snap);
        snap
    }

    #[test]
    fn a_car_rests_on_a_roof_and_its_tires_hold_it_to_the_field() {
        if !meshes_loaded() {
            return;
        }
        let place = |sim: &mut Sim| {
            let lower = Body {
                pos: Vec3A::new(0.0, -2000.0, CAR_REST_Z),
                ..Body::RESTING
            };
            let upper = Body {
                pos: Vec3A::new(0.0, -2000.0, CAR_REST_Z + ROOF_LIFT + 5.0),
                rot: Mat3A::from_rotation_z(0.2),
                ..Body::RESTING
            };
            let ball = Body {
                pos: Vec3A::new(3000.0, 3000.0, BALL_RADIUS),
                ..Body::RESTING
            };
            sim.place(ball, &[(lower, 50.0, true), (upper, 50.0, false)]);
        };
        // Left alone, it settles on the roof, on its wheels.
        let mut sim = Sim::new(1, true, 0);
        place(&mut sim);
        let snap = run(&mut sim, 240);
        let rel = relative(&snap);
        // Turned on the roof it sits a little lower and off centre (its hitbox is ahead of its origin).
        assert!(
            (45.0..=62.0).contains(&rel.z) && rel.truncate().length() < 40.0,
            "{rel}"
        );
        assert!(snap.cars[1].on_ground);
        // The carrier drives off gently: the upper car stays put on the field and falls off the back.
        let mut sim = Sim::new(1, true, 0);
        place(&mut sim);
        run(&mut sim, 60);
        sim.set_controls(
            0,
            Controls {
                throttle: 0.3,
                ..Controls::default()
            },
        );
        let snap = run(&mut sim, 240);
        // Identity rotation faces +x.
        assert!(snap.cars[0].body.pos.x > 300.0, "the carrier moved on");
        assert!(
            snap.cars[1].body.pos.x.abs() < 80.0 && snap.cars[1].body.pos.z < 25.0,
            "the upper car stayed and fell to the floor: {}",
            snap.cars[1].body.pos
        );
    }

    #[test]
    fn roof_starts_rest_on_the_roof_and_falling_starts_fall_beside_it() {
        if !meshes_loaded() {
            return;
        }
        for seed in 0..40 {
            let mut rng = fastrand::Rng::with_seed(seed);
            let mut sim = Sim::new(1, true, seed);
            apply(&mut sim, &mut rng, 1.0, 0.0);
            let snap = run(&mut sim, 30);
            let rel = relative(&snap);
            assert!(
                (45.0..=64.0).contains(&rel.z) && rel.truncate().length() < 50.0,
                "seed {seed}: {rel}"
            );
            assert!(snap.ball.pos.distance(snap.cars[0].body.pos) > BALL_CLEARANCE - 200.0);

            let mut sim = Sim::new(1, true, seed);
            apply(&mut sim, &mut rng, 0.0, 1000.0);
            let mut snap = GameSnapshot::default();
            sim.read(&mut snap);
            let rel = snap.cars[1].body.pos - snap.cars[0].body.pos;
            assert!(snap.cars[1].body.pos.z >= 120.0 && !snap.cars[1].on_ground);
            assert!(
                (150.0..=701.0).contains(&rel.truncate().length()),
                "seed {seed}"
            );
        }
    }
}
