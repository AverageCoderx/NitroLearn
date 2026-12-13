//! Gaining speed without boost: dodges, dashes, wavedashes, throttle, slopes.

use crate::custom::prelude::*;

/// The car's top speed (uu/s).
const TOP_SPEED: f32 = 2300.0;

/// On each step the car spends no boost: its change of speed over 2300 uu/s. A gain is paid in full; a loss is
/// charged × `loss_share`, so slowing down and speeding up again earns nothing. Steps that spend boost pay 0, and
/// so do steps where the car is demolished. From 0 to top speed without boost pays 1 in all.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeedGainNoBoost {
    /// How much a loss of speed (on a step without boost) is charged against the gains: 1 charges it in full, so
    /// only speed truly gained and kept is paid (braking and driving off again, or jumping and falling, earns
    /// nothing); 0 pays the gains alone, which a bot can farm by slowing down and speeding up again.
    #[serde(default = "one")]
    pub loss_share: f32,
}

fn one() -> f32 {
    1.0
}

impl Reward for SpeedGainNoBoost {
    fn value(&self, prev: &GameSnapshot, cur: &GameSnapshot, _: &StepEvents, car: usize) -> f32 {
        let (before, now) = (&prev.cars[car], &cur.cars[car]);
        if before.is_demoed || now.is_demoed || now.boost < before.boost {
            return 0.0;
        }
        let change = (now.body.vel.length() - before.body.vel.length()) / TOP_SPEED;
        if change >= 0.0 {
            change
        } else {
            self.loss_share * change
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet};
    use crate::custom::library::aerial_kit::assert_listed;

    #[test]
    fn listed() {
        assert_listed("speed_gain_no_boost", 1);
    }

    #[test]
    fn pays_speed_gained_without_boost_and_charges_speed_lost() {
        let reward: SpeedGainNoBoost = serde_json::from_value(serde_json::json!({})).unwrap();
        let mut prev = game(
            Vec3A::new(0.0, 0.0, 93.15),
            &[
                (Team::Blue, Vec3A::new(0.0, -2000.0, 17.0)),
                (Team::Orange, Vec3A::new(0.0, 2000.0, 17.0)),
            ],
        );
        prev.cars[0].boost = 50.0;
        prev.cars[0].body.vel = Vec3A::new(0.0, 1000.0, 0.0);
        prev.cars[1].body.vel = Vec3A::new(0.0, -1000.0, 0.0);
        let mut cur = prev.clone();
        cur.cars[0].body.vel = Vec3A::new(0.0, 1460.0, 0.0);
        cur.cars[1].body.vel = Vec3A::new(0.0, -1460.0, 0.0);
        assert!(
            (reward.value(&prev, &cur, &quiet(2), 0) - 0.2).abs() < 1e-6,
            "a dodge's gain"
        );
        assert!(
            (reward.value(&prev, &cur, &quiet(2), 1) - 0.2).abs() < 1e-6,
            "Orange alike"
        );
        assert!(
            (reward.value(&cur, &prev, &quiet(2), 0) + 0.2).abs() < 1e-6,
            "a loss is charged"
        );
        cur.cars[0].boost = 47.0;
        assert_eq!(
            reward.value(&prev, &cur, &quiet(2), 0),
            0.0,
            "boosting pays nothing"
        );
        cur.cars[0].boost = 62.0;
        assert!(
            (reward.value(&prev, &cur, &quiet(2), 0) - 0.2).abs() < 1e-6,
            "a boost pad is not boosting"
        );
        cur.cars[0].is_demoed = true;
        assert_eq!(reward.value(&prev, &cur, &quiet(2), 0), 0.0, "demolished");

        let gains_only: SpeedGainNoBoost =
            serde_json::from_value(serde_json::json!({"loss_share": 0.0})).unwrap();
        let mut slower = prev.clone();
        slower.cars[0].body.vel = Vec3A::new(0.0, 500.0, 0.0);
        assert_eq!(gains_only.value(&prev, &slower, &quiet(2), 0), 0.0);
    }
}
