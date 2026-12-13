//! A completed pass: the passer is paid when a teammate's touch follows its own, by the definition the
//! team-play helpers share (`crate::teamplay`).

use crate::custom::prelude::*;
use crate::teamplay::Passing;

/// +1 to a car on the step a teammate touches the ball next after it, within `max_seconds`, with the ball
/// at least `min_travel` from where the car's touch left it (an opponent's touch between breaks the pass);
/// `receiver_share` to the teammate who took it. 0 otherwise, and always in 1v1.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassCompleted {
    /// The longest time (s) from the pass to the teammate's touch.
    #[serde(default = "pass_seconds")]
    pub max_seconds: f32,
    /// How far (uu) the ball must have gone between the two touches.
    #[serde(default = "pass_travel")]
    pub min_travel: f32,
    /// What the receiver gets, as a share of the passer's 1 (0: the passer alone is paid).
    #[serde(default)]
    pub receiver_share: f32,
}

fn pass_seconds() -> f32 {
    3.0
}

fn pass_travel() -> f32 {
    500.0
}

impl Reward for PassCompleted {
    /// The episode's last touch, kept alike in every car's memory (`Passing`).
    fn memory(&self) -> usize {
        Passing::MEMORY
    }

    fn value_remembering(
        &self,
        _prev: &GameSnapshot,
        cur: &GameSnapshot,
        events: &StepEvents,
        car: usize,
        memory: &mut [f32],
    ) -> f32 {
        let mut passing = Passing::from_memory(memory);
        let mut paid = 0.0;
        passing.step(cur, events, self.max_seconds, self.min_travel, |pass| {
            if pass.passer == car {
                paid += 1.0;
            }
            if pass.receiver == car {
                paid += self.receiver_share;
            }
        });
        passing.to_memory(memory);
        paid
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet, touched};

    #[test]
    fn its_defaults_are_the_statistics_rules() {
        let r: PassCompleted = serde_json::from_value(serde_json::json!({})).unwrap();
        assert_eq!(
            (r.max_seconds, r.min_travel, r.receiver_share),
            (
                crate::teamplay::PASS_SECONDS,
                crate::teamplay::PASS_MIN_TRAVEL,
                0.0
            )
        );
    }

    #[test]
    fn pays_the_passer_and_the_receiver_share() {
        let reward: PassCompleted =
            serde_json::from_value(serde_json::json!({"receiver_share": 0.5})).unwrap();
        let at = |ball: Vec3A| {
            game(
                ball,
                &[
                    (Team::Blue, Vec3A::new(0.0, -500.0, 17.0)),
                    (Team::Blue, Vec3A::new(1000.0, 0.0, 17.0)),
                    (Team::Orange, Vec3A::new(0.0, 3000.0, 17.0)),
                ],
            )
        };
        let (here, there) = (
            at(Vec3A::new(0.0, 0.0, 93.15)),
            at(Vec3A::new(900.0, 0.0, 93.15)),
        );
        let mut memory = vec![vec![0.0; reward.memory()]; 3];
        let mut step = |g: &GameSnapshot, events: StepEvents| {
            [0, 1, 2].map(|car| reward.value_remembering(g, g, &events, car, &mut memory[car]))
        };
        assert_eq!(step(&here, touched(quiet(3), 0)), [0.0; 3]);
        assert_eq!(step(&there, quiet(3)), [0.0; 3]);
        assert_eq!(step(&there, touched(quiet(3), 1)), [1.0, 0.5, 0.0]);
        assert_eq!(
            step(&there, touched(quiet(3), 0)),
            [0.0; 3],
            "the ball has not moved"
        );
    }
}
