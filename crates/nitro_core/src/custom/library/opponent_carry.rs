//! Carrying the opponent's car on this car's roof and driving it around, off the floor.
//!
//! In RocketSim a car on another's roof is held to the field by its own tires, not carried by the roof, so the
//! carrier has to keep its roof under it (`crate::carry_starts`). The starts to learn it from are the
//! `opponent_carry` state setter's.
//! group: moves

use crate::custom::prelude::*;

/// Paid while the nearest opponent rests on this car's roof, off the floor: `carry_per_second` a second,
/// more the faster this car moves (`speed_bonus`, at top speed) and the longer the carry has lasted
/// (`streak_bonus`, after `streak_full_seconds`). A carry of at least `min_carry_seconds` that ends costs
/// `drop_penalty` once. `under_weight` pays getting under an opponent in the air as a difference of
/// closeness (so it adds up to nothing over a round trip): closeness is 1 on the roof, else up to 0.8 with
/// the car right under an opponent off the floor and below `under_max_height`, falling to 0 at
/// `under_reach` uu away (flat distance). Remembers the carry's length.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpponentCarry {
    /// Pay per second of carrying.
    #[serde(default = "one")]
    pub carry_per_second: f32,
    /// Extra share of the carry pay at top speed (in proportion to this car's flat speed).
    #[serde(default = "one")]
    pub speed_bonus: f32,
    /// Extra share of the carry pay once the carry has lasted `streak_full_seconds`.
    #[serde(default = "one")]
    pub streak_bonus: f32,
    /// Carry length (seconds) at which `streak_bonus` is paid in full.
    #[serde(default = "five")]
    pub streak_full_seconds: f32,
    /// Paid once (as a cost) when a carry of at least `min_carry_seconds` ends.
    #[serde(default = "one")]
    pub drop_penalty: f32,
    /// Shortest carry (seconds) whose end costs `drop_penalty`.
    #[serde(default = "half")]
    pub min_carry_seconds: f32,
    /// Weight of getting under an opponent in the air (0 = off).
    #[serde(default)]
    pub under_weight: f32,
    /// Flat distance (uu) at which getting under pays nothing.
    #[serde(default = "under_reach")]
    pub under_reach: f32,
    /// Highest opponent (its centre, uu) that getting under pays for.
    #[serde(default = "under_max_height")]
    pub under_max_height: f32,
}

fn one() -> f32 {
    1.0
}

fn five() -> f32 {
    5.0
}

fn half() -> f32 {
    0.5
}

fn under_reach() -> f32 {
    800.0
}

fn under_max_height() -> f32 {
    700.0
}

/// An opponent this high (its centre, uu) or higher is off the floor (one at rest on its wheels: 17).
const OFF_FLOOR_Z: f32 = 45.0;
/// Where a car on the roof sits in the carrier's frame (uu): above it, and over the roof.
const ROOF_Z: (f32, f32) = (35.0, 110.0);
const ROOF_HALF_LENGTH: f32 = 100.0;
const ROOF_HALF_WIDTH: f32 = 80.0;
/// Closeness right under an opponent in the air (the roof itself is 1).
const UNDER_TOP: f32 = 0.8;

/// The nearest opponent of `car`, if any is in play.
fn nearest_opponent(game: &GameSnapshot, car: usize) -> Option<usize> {
    let me = game.cars[car].body.pos;
    opponents(game, car)
        .filter(|&o| !game.cars[o].is_demoed)
        .min_by(|&a, &b| {
            let d = |o: usize| game.cars[o].body.pos.distance_squared(me);
            d(a).total_cmp(&d(b))
        })
}

/// Opponent `other` rests on `car`'s roof, off the floor.
pub fn on_roof(game: &GameSnapshot, car: usize, other: usize) -> bool {
    let (me, them) = (&game.cars[car], &game.cars[other]);
    if me.is_demoed || them.is_demoed || them.body.pos.z < OFF_FLOOR_Z {
        return false;
    }
    let rel = me.body.rot.transpose() * (them.body.pos - me.body.pos);
    (ROOF_Z.0..=ROOF_Z.1).contains(&rel.z)
        && rel.x.abs() <= ROOF_HALF_LENGTH
        && rel.y.abs() <= ROOF_HALF_WIDTH
}

impl OpponentCarry {
    fn closeness(&self, game: &GameSnapshot, car: usize) -> f32 {
        let Some(other) = nearest_opponent(game, car) else {
            return 0.0;
        };
        if on_roof(game, car, other) {
            return 1.0;
        }
        let them = &game.cars[other];
        if them.on_ground
            || them.body.pos.z < OFF_FLOOR_Z
            || them.body.pos.z > self.under_max_height
        {
            return 0.0;
        }
        let flat = (them.body.pos - game.cars[car].body.pos)
            .truncate()
            .length();
        UNDER_TOP * (1.0 - flat / self.under_reach).max(0.0)
    }
}

impl Reward for OpponentCarry {
    fn memory(&self) -> usize {
        1
    }

    fn value_remembering(
        &self,
        prev: &GameSnapshot,
        cur: &GameSnapshot,
        events: &StepEvents,
        car: usize,
        memory: &mut [f32],
    ) -> f32 {
        let dt = if events.step_seconds > 0.0 {
            events.step_seconds
        } else {
            8.0 * TICK_SECONDS
        };
        let streak = memory[0];
        let carrying = nearest_opponent(cur, car).is_some_and(|o| on_roof(cur, car, o));
        let mut pay = 0.0;
        if carrying {
            let speed = cur.cars[car].body.vel.truncate().length() / CAR_MAX_SPEED;
            let held = (streak / self.streak_full_seconds).min(1.0);
            pay += self.carry_per_second
                * dt
                * (1.0 + self.speed_bonus * speed.min(1.0))
                * (1.0 + self.streak_bonus * held);
            memory[0] = streak + dt;
        } else {
            if streak >= self.min_carry_seconds {
                pay -= self.drop_penalty;
            }
            memory[0] = 0.0;
        }
        if self.under_weight != 0.0 {
            pay += self.under_weight * (self.closeness(cur, car) - self.closeness(prev, car));
        }
        pay
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet};

    fn reward(json: serde_json::Value) -> OpponentCarry {
        serde_json::from_value(json).unwrap()
    }

    /// Blue at the origin facing +x; Orange at `rel` from it (in Blue's frame = the world's here).
    fn pair(rel: Vec3A) -> GameSnapshot {
        let mut g = game(
            Vec3A::new(2000.0, 2000.0, 93.0),
            &[
                (Team::Blue, Vec3A::new(0.0, 0.0, 17.0)),
                (Team::Orange, Vec3A::new(0.0, 0.0, 17.0) + rel),
            ],
        );
        g.cars[1].on_ground = rel.z < 1.0;
        g
    }

    #[test]
    fn the_roof_counts_off_the_floor_only_and_turns_with_the_carrier() {
        assert!(on_roof(&pair(Vec3A::new(0.0, 0.0, 58.0)), 0, 1));
        assert!(on_roof(&pair(Vec3A::new(-90.0, 60.0, 50.0)), 0, 1));
        assert!(
            !on_roof(&pair(Vec3A::new(0.0, 0.0, 0.0)), 0, 1),
            "beside it on the floor"
        );
        assert!(
            !on_roof(&pair(Vec3A::new(0.0, 0.0, 200.0)), 0, 1),
            "far above"
        );
        assert!(
            !on_roof(&pair(Vec3A::new(150.0, 0.0, 58.0)), 0, 1),
            "off the nose"
        );
        // The carrier turned 90 degrees: its roof runs along the world's y.
        let mut g = pair(Vec3A::new(0.0, 95.0, 58.0));
        assert!(!on_roof(&g, 0, 1));
        g.cars[0].body.rot = Mat3A::from_rotation_z(std::f32::consts::FRAC_PI_2);
        assert!(on_roof(&g, 0, 1));
        // Only the carrier is paid: the car on top has nothing on its own roof.
        assert!(!on_roof(&g, 1, 0));
    }

    #[test]
    fn pays_per_second_more_when_fast_and_long_and_charges_a_drop() {
        let r = reward(serde_json::json!({ "under_weight": 0.0 }));
        let events = quiet(2);
        let dt = events.step_seconds;
        let mut g = pair(Vec3A::new(0.0, 0.0, 58.0));
        let mut memory = [0.0f32];
        let first = r.value_remembering(&g, &g, &events, 0, &mut memory);
        assert!((first - dt).abs() < 1e-6, "slow, fresh: the base pay");
        assert!((memory[0] - dt).abs() < 1e-6);
        g.cars[0].body.vel = Vec3A::new(CAR_MAX_SPEED, 0.0, 0.0);
        memory[0] = 5.0;
        let fast_long = r.value_remembering(&g, &g, &events, 0, &mut memory);
        assert!((fast_long - dt * 4.0).abs() < 1e-5, "{fast_long}");
        // The opponent drops to the floor: one cost, then nothing.
        let floor = pair(Vec3A::new(300.0, 0.0, 0.0));
        assert_eq!(
            r.value_remembering(&g, &floor, &events, 0, &mut memory),
            -1.0
        );
        assert_eq!(memory[0], 0.0);
        assert_eq!(
            r.value_remembering(&floor, &floor, &events, 0, &mut memory),
            0.0
        );
        // A carry shorter than min_carry_seconds ends free.
        memory[0] = 0.2;
        assert_eq!(
            r.value_remembering(&g, &floor, &events, 0, &mut memory),
            0.0
        );
        // The car on top earns nothing.
        let mut top = [0.0f32];
        assert_eq!(r.value_remembering(&g, &g, &events, 1, &mut top), 0.0);
    }

    #[test]
    fn getting_under_pays_the_change_in_closeness_and_adds_to_nothing_round_trip() {
        let r = reward(serde_json::json!({
            "under_weight": 2.0, "carry_per_second": 0.0, "drop_penalty": 0.0
        }));
        let events = quiet(2);
        let far = pair(Vec3A::new(800.0, 0.0, 300.0));
        let near = pair(Vec3A::new(200.0, 0.0, 300.0));
        let roof = pair(Vec3A::new(0.0, 0.0, 58.0));
        let mut memory = [0.0f32];
        let a = r.value_remembering(&far, &near, &events, 0, &mut memory);
        assert!((a - 2.0 * 0.8 * 0.75).abs() < 1e-5, "{a}");
        let b = r.value_remembering(&near, &roof, &events, 0, &mut memory);
        assert!((b - 2.0 * (1.0 - 0.6)).abs() < 1e-5, "{b}");
        let c = r.value_remembering(&roof, &far, &events, 0, &mut memory);
        assert!((a + b + c).abs() < 1e-5);
        // An opponent on the floor, or too high, pays nothing to be near.
        let floor = pair(Vec3A::new(200.0, 0.0, 0.0));
        let high = pair(Vec3A::new(200.0, 0.0, 900.0));
        assert_eq!(
            r.value_remembering(&floor, &floor, &events, 0, &mut memory),
            0.0
        );
        assert_eq!(r.closeness(&high, 0), 0.0);
    }
}
