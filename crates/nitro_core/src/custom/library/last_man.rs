//! The last man: a team with nobody between the ball and its own goal. Its deepest car pays, by the
//! definition the team-play helpers share (`crate::teamplay`).

use crate::custom::prelude::*;
use crate::teamplay::{deepest, has_teammate, nobody_back};

/// −1 every step this car is its team's deepest (nearest its own goal line) and still in front of the ball
/// with every teammate: nobody is between the ball and the net. Demolished cars do not count. 0 otherwise,
/// and always in 1v1.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LastMan {
    // no settings
}

impl Reward for LastMan {
    fn every_step(&self) -> bool {
        true
    }

    fn value(&self, _prev: &GameSnapshot, cur: &GameSnapshot, _: &StepEvents, car: usize) -> f32 {
        let team = cur.cars[car].team;
        if has_teammate(cur, car) && nobody_back(cur, team) && deepest(cur, team) == Some(car) {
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
    fn the_deepest_car_pays_when_nobody_is_back() {
        let reward: LastMan = serde_json::from_value(serde_json::json!({})).unwrap();
        let at = |blue: f32| {
            game(
                Vec3A::new(0.0, 0.0, 93.15),
                &[
                    (Team::Blue, Vec3A::new(0.0, 900.0, 17.0)),
                    (Team::Blue, Vec3A::new(0.0, blue, 17.0)),
                    (Team::Orange, Vec3A::new(0.0, 2000.0, 17.0)),
                ],
            )
        };
        let paid = |g: GameSnapshot| [0, 1, 2].map(|car| reward.value(&g, &g, &quiet(3), car));
        assert_eq!(
            paid(at(300.0)),
            [0.0, -1.0, 0.0],
            "Orange alone: no teammate"
        );
        assert_eq!(paid(at(-300.0)), [0.0; 3], "car 1 is back");
    }
}
