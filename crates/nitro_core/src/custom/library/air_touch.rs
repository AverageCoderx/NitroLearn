//! A touch of the ball high and long into the air (AirTouchReward).
//! From community GigaLearn bots' rewards (their CommonRewards.h), whose author let them be used (CREDITS.md).
//! Changed: nothing.

use crate::custom::prelude::*;

/// The air time that counts in full (seconds).
const MAX_TIME_IN_AIR: f32 = 1.75;

/// On a touch: the smaller of the car's time in the air (as a share of 1.75 s) and the ball's height (as a
/// share of the ceiling's), 0 to 1. 0 without a touch.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AirTouch {
    // no settings
}

impl Reward for AirTouch {
    fn value(
        &self,
        _prev: &GameSnapshot,
        cur: &GameSnapshot,
        events: &StepEvents,
        car: usize,
    ) -> f32 {
        if !events.cars[car].touched_ball {
            return 0.0;
        }
        let air = events.detail(car).air_time.min(MAX_TIME_IN_AIR) / MAX_TIME_IN_AIR;
        air.min(cur.ball.pos.z / CEILING_Z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet, touched};

    #[test]
    fn pays_the_smaller_of_air_time_and_height_on_a_touch() {
        let r: AirTouch = serde_json::from_value(serde_json::json!({})).unwrap();
        let g = game(
            Vec3A::new(0.0, 0.0, 1022.0),
            &[
                (Team::Blue, Vec3A::new(0.0, -100.0, 950.0)),
                (Team::Orange, Vec3A::new(0.0, 100.0, 950.0)),
            ],
        );
        let mut events = touched(quiet(2), 0);
        events.details[0].air_time = 0.875;
        assert!((r.value(&g, &g, &events, 0) - 0.5).abs() < 1e-6);
        events.details[0].air_time = 0.35;
        assert!((r.value(&g, &g, &events, 0) - 0.2).abs() < 1e-6);
        events.details[0].air_time = 5.0;
        assert!(
            (r.value(&g, &g, &events, 0) - 0.5).abs() < 1e-6,
            "the ball's height"
        );
        assert_eq!(r.value(&g, &g, &events, 1), 0.0, "no touch");
        let mut orange = touched(quiet(2), 1);
        orange.details[1].air_time = 0.875;
        assert!((r.value(&g, &g, &orange, 1) - 0.5).abs() < 1e-6);
    }
}
