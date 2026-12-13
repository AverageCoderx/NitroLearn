//! Kickoff roles: in team kickoffs one car goes and the others do not. A car that went for the ball while a
//! teammate nearer it went too pays (`crate::teamplay`).

use crate::custom::prelude::*;
use crate::teamplay::{KickoffWatch, kickoff_charged};

/// −1 on the step of a kickoff's first touch to each car that went for the ball (within 500 uu of it or
/// closing on it at 1200 uu/s or more) while a teammate nearer the ball went too. 0 otherwise, and always in
/// 1v1.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KickoffRoles {
    // no settings
}

impl Reward for KickoffRoles {
    /// Whether a kickoff is in progress, kept alike in every car's memory.
    fn memory(&self) -> usize {
        KickoffWatch::MEMORY
    }

    fn value_remembering(
        &self,
        _prev: &GameSnapshot,
        cur: &GameSnapshot,
        events: &StepEvents,
        car: usize,
        memory: &mut [f32],
    ) -> f32 {
        let mut watch = KickoffWatch::from_memory(memory);
        let ended = watch.step(cur, events);
        watch.to_memory(memory);
        if ended && kickoff_charged(cur, car) {
            -1.0
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet, touched};

    #[test]
    fn the_farther_of_two_goers_pays_at_the_first_touch() {
        let reward: KickoffRoles = serde_json::from_value(serde_json::json!({})).unwrap();
        let start = game(
            Vec3A::new(0.0, 0.0, 93.15),
            &[
                (Team::Blue, Vec3A::new(-2000.0, -2500.0, 17.0)),
                (Team::Blue, Vec3A::new(0.0, -4500.0, 17.0)),
                (Team::Orange, Vec3A::new(0.0, 4500.0, 17.0)),
            ],
        );
        let mut touch = start.clone();
        touch.ball.vel = Vec3A::new(0.0, 300.0, 0.0);
        touch.cars[0].body.pos = Vec3A::new(-100.0, -150.0, 17.0);
        touch.cars[1].body.pos = Vec3A::new(0.0, -1500.0, 17.0);
        touch.cars[1].body.vel = Vec3A::new(0.0, 1500.0, 0.0);
        let mut memory = vec![vec![0.0; reward.memory()]; 3];
        let mut step = |g: &GameSnapshot, events: StepEvents| {
            [0, 1, 2].map(|car| reward.value_remembering(g, g, &events, car, &mut memory[car]))
        };
        assert_eq!(step(&start, quiet(3)), [0.0; 3]);
        assert_eq!(step(&touch, touched(quiet(3), 0)), [0.0, -1.0, 0.0]);
        assert_eq!(
            step(&touch, touched(quiet(3), 0)),
            [0.0; 3],
            "only the kickoff's first touch"
        );
    }
}
