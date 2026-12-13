//! Clearing the way in front of the opponents' net while the ball rolls in: a little every step, more for a
//! bump or a demo there (DribbleAirdribbleBumpDemoReward).
//! From community GigaLearn bots' rewards (their CommonRewards.h), whose author let them be used (CREDITS.md).
//! Changed: the field checks were written for Blue only (the +y net); they now hold for either team.

use crate::custom::prelude::*;

/// Every step the ball is within 520 uu of the opponents' goal line, in front of the goal and moving toward
/// it, with the car between it and the net: 0.001, plus 0.5 (bump) or 1 (demo) × the ball's speed toward
/// the net / 1000 for a bump or demo of an opponent then. 0 otherwise. (Despite the name nothing checks a
/// dribble.)
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DribbleAirdribbleBumpDemo {
    // no settings
}

impl Reward for DribbleAirdribbleBumpDemo {
    fn every_step(&self) -> bool {
        true
    }

    fn value(
        &self,
        _prev: &GameSnapshot,
        cur: &GameSnapshot,
        events: &StepEvents,
        car: usize,
    ) -> f32 {
        let me = &cur.cars[car];
        let (ball, ball_vel, pos) = (
            as_blue(me.team, cur.ball.pos),
            as_blue(me.team, cur.ball.vel),
            as_blue(me.team, me.body.pos),
        );
        let ball_in = ball.y > 4600.0 && ball.x.abs() < GOAL_HALF_WIDTH && ball_vel.y > 0.0;
        if !(ball_in && pos.y > ball.y && pos.x.abs() < GOAL_HALF_WIDTH) {
            return 0.0;
        }
        let happened = events.cars[car];
        let mut reward = 0.001;
        if happened.bumped_opponent {
            reward += 0.5 * (ball_vel.y / 1000.0);
        }
        if happened.demoed_opponent {
            reward += 1.0 * (ball_vel.y / 1000.0);
        }
        reward
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet};

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    fn scene(team: Team, sign: f32) -> GameSnapshot {
        let mut g = game(
            Vec3A::new(100.0 * sign, 4800.0 * sign, 93.15),
            &[(team, Vec3A::new(-200.0 * sign, 5000.0 * sign, 17.0))],
        );
        g.ball.vel = Vec3A::new(0.0, 2000.0 * sign, 0.0);
        g
    }

    #[test]
    fn pays_in_front_of_the_net_more_for_a_bump_or_demo_for_either_team() {
        let r: DribbleAirdribbleBumpDemo = serde_json::from_value(serde_json::json!({})).unwrap();
        let blue = scene(Team::Blue, 1.0);
        assert!(close(r.value(&blue, &blue, &quiet(1), 0), 0.001));
        let mut events = quiet(1);
        events.cars[0].bumped_opponent = true;
        assert!(close(r.value(&blue, &blue, &events, 0), 0.001 + 1.0));
        events.cars[0].demoed_opponent = true;
        assert!(close(r.value(&blue, &blue, &events, 0), 0.001 + 1.0 + 2.0));
        let orange = scene(Team::Orange, -1.0);
        assert!(close(r.value(&orange, &orange, &events, 0), 0.001 + 3.0));
        // Orange in front of its own net (Blue's scene) and Blue with the ball rolling out: nothing.
        let mut wrong = blue.clone();
        wrong.cars[0].team = Team::Orange;
        assert_eq!(r.value(&wrong, &wrong, &events, 0), 0.0);
        let mut out = blue.clone();
        out.ball.vel.y = -100.0;
        assert_eq!(r.value(&out, &out, &events, 0), 0.0);
        let mut behind = blue.clone();
        behind.cars[0].body.pos.y = 4000.0;
        assert_eq!(r.value(&behind, &behind, &events, 0), 0.0);
    }
}
