//! Double commits: two teammates going for the same ball. The one farther from the ball pays, by the
//! definition the team-play helpers share (`crate::teamplay`).

use crate::custom::prelude::*;
use crate::teamplay::double_commit_charged;

/// −1 every step this car and a teammate nearer the ball are both going for it: within `distance` of the
/// ball and closing on it at `speed` or more (neither demolished). The nearer car pays nothing. 0 otherwise,
/// and always in 1v1.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DoubleCommit {
    /// How near the ball (uu) a car going for it is.
    #[serde(default = "commit_distance")]
    pub distance: f32,
    /// How fast (uu/s) it closes on the ball.
    #[serde(default = "commit_speed")]
    pub speed: f32,
}

fn commit_distance() -> f32 {
    800.0
}

fn commit_speed() -> f32 {
    500.0
}

impl Reward for DoubleCommit {
    fn every_step(&self) -> bool {
        true
    }

    fn value(&self, _prev: &GameSnapshot, cur: &GameSnapshot, _: &StepEvents, car: usize) -> f32 {
        if double_commit_charged(cur, car, self.distance, self.speed) {
            -1.0
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet};

    #[test]
    fn its_defaults_are_the_statistics_rules() {
        let r: DoubleCommit = serde_json::from_value(serde_json::json!({})).unwrap();
        assert_eq!(
            (r.distance, r.speed),
            (
                crate::teamplay::COMMIT_DISTANCE,
                crate::teamplay::COMMIT_SPEED
            )
        );
    }

    #[test]
    fn the_farther_teammate_pays() {
        let reward: DoubleCommit = serde_json::from_value(serde_json::json!({})).unwrap();
        let mut g = game(
            Vec3A::new(0.0, 0.0, 93.15),
            &[
                (Team::Blue, Vec3A::new(0.0, -300.0, 17.0)),
                (Team::Blue, Vec3A::new(0.0, -700.0, 17.0)),
                (Team::Orange, Vec3A::new(0.0, 400.0, 17.0)),
            ],
        );
        for car in 0..3 {
            g.cars[car].body.vel = (g.ball.pos - g.cars[car].body.pos).normalize() * 1500.0;
        }
        let paid = [0, 1, 2].map(|car| reward.value(&g, &g, &quiet(3), car));
        assert_eq!(
            paid,
            [0.0, -1.0, 0.0],
            "an opponent going too is no double commit"
        );
    }
}
