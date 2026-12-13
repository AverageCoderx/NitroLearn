//! Flicks: a jump with the ball on the roof, and the flip that sends it (FlickReward).
//! From community GigaLearn bots' rewards (their CommonRewards.h), whose author let them be used (CREDITS.md).
//! Changed: the "ball on the car" test is written fresh: ball centre 100-160 uu above the car's and within
//! 100 uu sideways, for ball 113-173 uu high moving within 400 uu/s of the car. As before, nothing else checks
//! that the car is near the ball.

use crate::custom::prelude::*;

/// Ball on the roof: its centre this high above the car's (uu; the roof is about 40 uu above the car's
/// centre, the ball's radius 91.25) ...
const ROOF_LOW: f32 = 100.0;
const ROOF_HIGH: f32 = 160.0;
/// ... and at most this far from it across the field (uu).
const ROOF_REACH: f32 = 100.0;

fn on_roof(car: &Body, ball: &Body) -> bool {
    let offset = ball.pos - car.pos;
    (ROOF_LOW..=ROOF_HIGH).contains(&offset.z) && offset.truncate().length() <= ROOF_REACH
}

/// Every step the car is in the air with the ball on its roof: 1 while it still has a flip, 5 once it has
/// used it and spins faster than 3 rad/s about the field's x axis (the flick). 0 otherwise.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Flick {
    // no settings
}

impl Reward for Flick {
    fn every_step(&self) -> bool {
        true
    }

    fn value(
        &self,
        _prev: &GameSnapshot,
        cur: &GameSnapshot,
        _events: &StepEvents,
        car: usize,
    ) -> f32 {
        let me = &cur.cars[car];
        if me.on_ground || !on_roof(&me.body, &cur.ball) {
            0.0
        } else if me.can_flip {
            1.0
        } else if me.body.ang_vel.x.abs() > 3.0 {
            5.0
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet};

    fn carrying(team: Team) -> GameSnapshot {
        let sign = if team == Team::Blue { 1.0 } else { -1.0 };
        let mut g = game(
            Vec3A::new(20.0 * sign, 30.0 * sign, 190.0),
            &[(team, Vec3A::new(0.0, 0.0, 60.0))],
        );
        g.cars[0].on_ground = false;
        g
    }

    #[test]
    fn pays_the_jump_and_more_for_the_flick_for_either_team() {
        let r: Flick = serde_json::from_value(serde_json::json!({})).unwrap();
        let events = quiet(1);
        for team in [Team::Blue, Team::Orange] {
            let g = carrying(team);
            assert_eq!(r.value(&g, &g, &events, 0), 1.0, "{team:?}");
            let mut flicked = g.clone();
            flicked.cars[0].can_flip = false;
            assert_eq!(r.value(&flicked, &flicked, &events, 0), 0.0, "no spin yet");
            flicked.cars[0].body.ang_vel = Vec3A::new(-4.0, 0.0, 0.0);
            assert_eq!(r.value(&flicked, &flicked, &events, 0), 5.0);
        }
    }

    #[test]
    fn nothing_without_the_ball_on_the_roof_or_on_the_ground() {
        let r: Flick = serde_json::from_value(serde_json::json!({})).unwrap();
        let events = quiet(1);
        let mut ground = carrying(Team::Blue);
        ground.cars[0].on_ground = true;
        assert_eq!(r.value(&ground, &ground, &events, 0), 0.0);
        let mut aside = carrying(Team::Blue);
        aside.ball.pos.x = 300.0;
        assert_eq!(r.value(&aside, &aside, &events, 0), 0.0);
        let mut high = carrying(Team::Blue);
        high.ball.pos.z = 400.0;
        assert_eq!(r.value(&high, &high, &events, 0), 0.0);
    }
}
