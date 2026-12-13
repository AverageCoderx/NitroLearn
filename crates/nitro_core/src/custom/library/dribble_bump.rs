//! A bump of an opponent during (or straight after) a ground dribble (DribbleBumpReward).
//! From community GigaLearn bots' rewards (their CommonRewards.h), whose author let them be used (CREDITS.md).
//! Changed: nothing.

use crate::custom::prelude::*;

/// On a bump of an opponent while dribbling on the ground, or on the step after a dribble: 1 plus up to 0.5
/// for the car's speed, ×1.5 when supersonic, ×1.2 when it was already dribbling on the step before (1 to
/// 2.7). 0 otherwise.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DribbleBump {
    /// The ball's centre within this distance of the car's to count as a dribble (uu).
    #[serde(default = "max_dribble_distance")]
    pub max_dribble_distance: f32,
    /// The ball at least this far above the car (uu).
    #[serde(default = "min_height_difference")]
    pub min_height_difference: f32,
    /// The ball lower than this (uu).
    #[serde(default = "max_dribble_height")]
    pub max_dribble_height: f32,
    /// What a dribble bump is worth before the bonuses.
    #[serde(default = "base_reward")]
    pub base_reward: f32,
    /// Added at full speed (in proportion below it).
    #[serde(default = "speed_bonus")]
    pub speed_bonus: f32,
    /// The speed of the full bonus (uu/s).
    #[serde(default = "max_speed_for_bonus")]
    pub max_speed_for_bonus: f32,
}

fn max_dribble_distance() -> f32 {
    197.0
}

fn min_height_difference() -> f32 {
    110.0
}

fn max_dribble_height() -> f32 {
    300.0
}

fn base_reward() -> f32 {
    1.0
}

fn speed_bonus() -> f32 {
    0.5
}

fn max_speed_for_bonus() -> f32 {
    2300.0
}

impl Reward for DribbleBump {
    /// Whether the car was dribbling on the step before (0/1).
    fn memory(&self) -> usize {
        1
    }

    fn value_remembering(
        &self,
        _prev: &GameSnapshot,
        cur: &GameSnapshot,
        events: &StepEvents,
        car: usize,
        memory: &mut [f32],
    ) -> f32 {
        let me = &cur.cars[car];
        let ball = cur.ball.pos;
        let now = ball.distance(me.body.pos) < self.max_dribble_distance
            && ball.z > me.body.pos.z + self.min_height_difference
            && ball.z < self.max_dribble_height
            && me.on_ground;
        let was = memory[0] > 0.5;
        memory[0] = f32::from(u8::from(now));
        if !((was || now) && events.cars[car].bumped_opponent) {
            return 0.0;
        }
        // f32::min passes over the NaN of a 0 top speed set by hand.
        let speed = (me.body.vel.length() / self.max_speed_for_bonus).min(1.0);
        let mut reward = self.base_reward + self.speed_bonus * speed;
        if me.is_supersonic {
            reward *= 1.5;
        }
        if was {
            reward *= 1.2;
        }
        reward
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet};

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    fn bumped(cars: usize, car: usize) -> StepEvents {
        let mut events = quiet(cars);
        events.cars[car].bumped_opponent = true;
        events
    }

    #[test]
    fn a_bump_while_dribbling_pays_more_after_a_dribble_and_fresh_memory_starts_again() {
        let r: DribbleBump = serde_json::from_value(serde_json::json!({})).unwrap();
        let mut g = game(
            Vec3A::new(0.0, 30.0, 150.0),
            &[
                (Team::Blue, Vec3A::new(0.0, 0.0, 17.0)),
                (Team::Orange, Vec3A::new(0.0, 300.0, 17.0)),
            ],
        );
        g.cars[0].body.vel = Vec3A::new(0.0, 1150.0, 0.0);
        let mut memory = [0.0];
        let first = r.value_remembering(&g, &g, &bumped(2, 0), 0, &mut memory);
        assert!(close(first, 1.25), "1 + 0.5 × half speed: {first}");
        assert_eq!(memory[0], 1.0);
        let second = r.value_remembering(&g, &g, &bumped(2, 0), 0, &mut memory);
        assert!(close(second, 1.25 * 1.2));
        // The ball knocked away by the bump: the dribble of the step before still counts.
        let mut after = g.clone();
        after.ball.pos.z = 400.0;
        after.cars[0].is_supersonic = true;
        let third = r.value_remembering(&after, &after, &bumped(2, 0), 0, &mut memory);
        assert!(close(third, 1.25 * 1.5 * 1.2));
        assert_eq!(memory[0], 0.0);
        assert_eq!(
            r.value_remembering(&after, &after, &bumped(2, 0), 0, &mut memory),
            0.0
        );
        // No bump, or no dribble: nothing; a fresh episode's memory does not count the old dribble.
        let mut memory = [0.0];
        assert_eq!(r.value_remembering(&g, &g, &quiet(2), 0, &mut memory), 0.0);
        let mut fresh = [0.0];
        let mut air = g.clone();
        air.cars[0].on_ground = false;
        assert_eq!(
            r.value_remembering(&air, &air, &bumped(2, 0), 0, &mut fresh),
            0.0
        );
    }

    #[test]
    fn orange_is_paid_the_same() {
        let r: DribbleBump = serde_json::from_value(serde_json::json!({})).unwrap();
        let mut g = game(
            Vec3A::new(0.0, -30.0, 150.0),
            &[
                (Team::Blue, Vec3A::new(0.0, -300.0, 17.0)),
                (Team::Orange, Vec3A::new(0.0, 0.0, 17.0)),
            ],
        );
        g.cars[1].body.vel = Vec3A::new(0.0, -1150.0, 0.0);
        let mut memory = [0.0];
        assert!(close(
            r.value_remembering(&g, &g, &bumped(2, 1), 1, &mut memory),
            1.25
        ));
    }
}
