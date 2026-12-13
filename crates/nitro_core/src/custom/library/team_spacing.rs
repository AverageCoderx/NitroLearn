//! Keeping apart from teammates: a penalty for each one nearer than a set spacing.
//! From a community tournament bot's rewards (TeamSpacingReward), whose author let it be used.

use crate::custom::prelude::*;

/// Every step, for each teammate nearer than `min_spacing` (neither car demolished): minus how much nearer,
/// as a share of `min_spacing` (−1 at no distance, 0 at `min_spacing`), summed over teammates. 0 otherwise.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TeamSpacing {
    /// The spacing (uu) below which a teammate is too near.
    #[serde(default = "thousand")]
    pub min_spacing: f32,
}

fn thousand() -> f32 {
    1000.0
}

impl Reward for TeamSpacing {
    fn every_step(&self) -> bool {
        true
    }

    fn value(&self, _prev: &GameSnapshot, cur: &GameSnapshot, _: &StepEvents, car: usize) -> f32 {
        let me = &cur.cars[car];
        if me.is_demoed {
            return 0.0;
        }
        teammates(cur, car)
            .map(|mate| &cur.cars[mate])
            .filter(|mate| !mate.is_demoed)
            .map(|mate| me.body.pos.distance(mate.body.pos))
            // A spacing of 0 or less leaves nothing nearer, so nothing is divided by it.
            .filter(|&separation| separation < self.min_spacing)
            .map(|separation| -(1.0 - separation / self.min_spacing))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet};

    fn teams() -> GameSnapshot {
        game(
            Vec3A::new(0.0, 0.0, 93.15),
            &[
                (Team::Blue, Vec3A::new(0.0, -2000.0, 17.0)),
                (Team::Blue, Vec3A::new(500.0, -2000.0, 17.0)),
                (Team::Orange, Vec3A::new(0.0, 2000.0, 17.0)),
                (Team::Orange, Vec3A::new(-250.0, 2000.0, 17.0)),
                (Team::Orange, Vec3A::new(0.0, 4000.0, 17.0)),
            ],
        )
    }

    #[test]
    fn penalises_teammates_too_near() {
        let reward: TeamSpacing = serde_json::from_value(serde_json::json!({})).unwrap();
        let g = teams();
        assert!((reward.value(&g, &g, &quiet(5), 0) + 0.5).abs() < 1e-6);
        assert!((reward.value(&g, &g, &quiet(5), 1) + 0.5).abs() < 1e-6);
        assert!(
            (reward.value(&g, &g, &quiet(5), 3) + 0.75).abs() < 1e-6,
            "Orange alike; the far teammate does not count"
        );
        assert_eq!(reward.value(&g, &g, &quiet(5), 4), 0.0, "far from both");
        let mut demoed = g.clone();
        demoed.cars[1].is_demoed = true;
        assert_eq!(
            reward.value(&demoed, &demoed, &quiet(5), 0),
            0.0,
            "teammate demolished"
        );
        assert_eq!(
            reward.value(&demoed, &demoed, &quiet(5), 1),
            0.0,
            "itself demolished"
        );
        let none = TeamSpacing { min_spacing: 0.0 };
        assert_eq!(none.value(&g, &g, &quiet(5), 0), 0.0, "no spacing, no NaN");
    }
}
