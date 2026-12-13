//! Dribbling: the ball held just above the car (DribbleReward), and versions adding the ball's speed toward
//! the goal (FastDribbleTowardsGoalReward and its Punish version).
//! From community GigaLearn bots' rewards (their CommonRewards.h), whose author let them be used (CREDITS.md).
//! Changed: Dribble pays the step's amount (the original added it to a never-reset total paid to every car);
//! one source's `abs(ball.x < 3800)` read as |ball.x| < 3800; the ball-toward-goal part written fresh; the
//! dribble test compares real positions (the source compared their sizes, so a car at the ball's mirror-image
//! spot counted), and the toward-goal part's 0.25 is a setting, `toward_scale`.

use crate::custom::prelude::*;

/// The source's ball radius (92.75, not the game's 91.25).
const RADIUS: f32 = 92.75;

/// The dribble test: the ball 20 to 200 uu above its radius, and the car's x and y each within 150 uu of
/// the ball's.
fn dribbling(car: &CarSnapshot, ball: &Body) -> bool {
    let z = ball.pos.z;
    RADIUS + 20.0 < z
        && z < RADIUS + 200.0
        && (car.body.pos.x - ball.pos.x).abs() < 150.0
        && (car.body.pos.y - ball.pos.y).abs() < 150.0
}

/// The fast-dribble total before its clamp, or None when not dribbling: 0.2 (0.75 on a touch) plus
/// `toward_scale` times the ball's velocity toward the back of the net (in units of the ball's top speed).
fn fast_dribble(
    cur: &GameSnapshot,
    events: &StepEvents,
    car: usize,
    own_goal: bool,
    max_ball_x: f32,
    toward_scale: f32,
) -> Option<f32> {
    let me = &cur.cars[car];
    if !dribbling(me, &cur.ball) || cur.ball.pos.x.abs() >= max_ball_x {
        return None;
    }
    let touch: f32 = if events.cars[car].touched_ball {
        0.8
    } else {
        0.0
    };
    let held = (0.2 + touch).min(0.75);
    let net = if own_goal {
        own_net_back(me.team)
    } else {
        attack_net_back(me.team)
    };
    let toward = (net - cur.ball.pos).normalize_or_zero().dot(cur.ball.vel) / BALL_MAX_SPEED;
    Some(held + toward_scale * toward)
}

fn quarter() -> f32 {
    0.25
}

/// Every step the ball is held just above the car (The dribble test): 0.2, or 1 on a step the car also
/// touches it. 0 otherwise.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dribble {
    // no settings
}

impl Reward for Dribble {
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
        if !dribbling(&cur.cars[car], &cur.ball) {
            0.0
        } else if events.cars[car].touched_ball {
            1.0
        } else {
            0.2
        }
    }
}

/// Every step of a dribble: 0.2 (0.75 on a touch) plus `toward_scale` (0.25) times the ball's speed toward
/// the opponents' net (as a share of 6000 uu/s; less when it goes the other way), kept within 0 to 1. 0 when
/// not dribbling.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FastDribbleTowardsGoal {
    /// true: the ball's speed toward the car's own net counts instead (false in the sources).
    #[serde(default)]
    pub own_goal: bool,
    /// No dribble counts with the ball further than this from the centre line, sideways (uu). 3800 in most
    /// sources; one had no limit (4096 or more turns it off).
    #[serde(default = "side_limit")]
    pub max_ball_x: f32,
    /// How much the ball's speed toward the net (share of 6000 uu/s) adds; the source's 0.25.
    #[serde(default = "quarter")]
    pub toward_scale: f32,
}

fn side_limit() -> f32 {
    3800.0
}

impl Reward for FastDribbleTowardsGoal {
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
        fast_dribble(
            cur,
            events,
            car,
            self.own_goal,
            self.max_ball_x,
            self.toward_scale,
        )
        .map_or(0.0, |r| r.clamp(0.0, 1.0))
    }
}

/// FastDribbleTowardsGoal kept within −1 to 1 instead of 0 to 1, so a dribble with the ball going away from
/// the net can pay a little less than nothing (−0.05 at most). 0 when not dribbling.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FastDribbleTowardsGoalPunish {
    /// true: the ball's speed toward the car's own net counts instead (false in the sources).
    #[serde(default)]
    pub own_goal: bool,
    /// How much the ball's speed toward the net (share of 6000 uu/s) adds; the source's 0.25.
    #[serde(default = "quarter")]
    pub toward_scale: f32,
}

impl Reward for FastDribbleTowardsGoalPunish {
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
        fast_dribble(
            cur,
            events,
            car,
            self.own_goal,
            side_limit(),
            self.toward_scale,
        )
        .map_or(0.0, |r| r.clamp(-1.0, 1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet, touched};

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    /// A car at (x, y) with the ball 150 uu up, 50 uu ahead of it toward +y, moving at `vel`.
    fn carrying(team: Team, x: f32, y: f32, vel: Vec3A) -> GameSnapshot {
        let mut g = game(
            Vec3A::new(x, y + 50.0, 150.0),
            &[(team, Vec3A::new(x, y, 17.0))],
        );
        g.ball.vel = vel;
        g
    }

    #[test]
    fn dribble_pays_the_step_and_does_not_add_up() {
        let r: Dribble = serde_json::from_value(serde_json::json!({})).unwrap();
        let g = carrying(Team::Blue, 500.0, -2000.0, Vec3A::ZERO);
        let events = quiet(1);
        assert!(close(r.value(&g, &g, &events, 0), 0.2));
        assert!(
            close(r.value(&g, &g, &events, 0), 0.2),
            "the same again, not 0.4"
        );
        assert!(close(r.value(&g, &g, &touched(quiet(1), 0), 0), 1.0));
        let mut low = g.clone();
        low.ball.pos.z = 100.0;
        assert_eq!(r.value(&low, &low, &events, 0), 0.0);
        let mut far = g.clone();
        far.ball.pos.y = -1500.0;
        assert_eq!(r.value(&far, &far, &events, 0), 0.0);
        let orange = carrying(Team::Orange, -500.0, 2000.0, Vec3A::ZERO);
        assert!(close(r.value(&orange, &orange, &events, 0), 0.2));
        let mut mirror = g.clone();
        mirror.cars[0].body.pos.y = 2000.0;
        assert_eq!(
            r.value(&mirror, &mirror, &events, 0),
            0.0,
            "the mirror-image spot is not a dribble"
        );
    }

    #[test]
    fn fast_dribble_adds_the_ball_speed_toward_the_net_for_either_team() {
        let r: FastDribbleTowardsGoal = serde_json::from_value(serde_json::json!({})).unwrap();
        assert!(!r.own_goal && r.max_ball_x == 3800.0);
        let events = quiet(1);
        let toward =
            |net: Vec3A, g: &GameSnapshot| (net - g.ball.pos).normalize().dot(g.ball.vel) / 6000.0;
        let blue = carrying(Team::Blue, 0.0, 0.0, Vec3A::new(0.0, 2400.0, 0.0));
        let along = toward(Vec3A::new(0.0, 6000.0, 321.3875), &blue);
        let paid = r.value(&blue, &blue, &events, 0);
        assert!(close(paid, 0.2 + 0.25 * along) && paid > 0.29);
        let mut mirrored = carrying(Team::Orange, 0.0, 0.0, Vec3A::new(0.0, -2400.0, 0.0));
        mirrored.ball.pos.y = -blue.ball.pos.y;
        assert!(close(r.value(&mirrored, &mirrored, &events, 0), paid));
        assert!(close(
            r.value(&blue, &blue, &touched(quiet(1), 0), 0),
            0.75 + 0.25 * along
        ));
        let away = carrying(Team::Blue, 0.0, 0.0, Vec3A::new(0.0, -6000.0, 0.0));
        assert_eq!(r.value(&away, &away, &events, 0), 0.0, "clamped at 0");
        let own = FastDribbleTowardsGoal {
            own_goal: true,
            max_ball_x: 3800.0,
            toward_scale: 0.25,
        };
        let back = toward(Vec3A::new(0.0, -6000.0, 321.3875), &away);
        assert!(
            close(own.value(&away, &away, &events, 0), 0.2 + 0.25 * back) && back > 0.99,
            "toward its own net"
        );
        let wide = carrying(Team::Blue, 3850.0, 0.0, Vec3A::ZERO);
        assert_eq!(r.value(&wide, &wide, &events, 0), 0.0);
        let no_limit = FastDribbleTowardsGoal {
            own_goal: false,
            max_ball_x: 5000.0,
            toward_scale: 0.25,
        };
        assert!(close(no_limit.value(&wide, &wide, &events, 0), 0.2));
        let stronger = FastDribbleTowardsGoal {
            toward_scale: 1.0,
            ..serde_json::from_value(serde_json::json!({})).unwrap()
        };
        assert!(close(stronger.value(&blue, &blue, &events, 0), 0.2 + along));
        let mut wide_left = wide.clone();
        wide_left.ball.pos.x = -3850.0;
        wide_left.cars[0].body.pos.x = -3850.0;
        assert_eq!(
            r.value(&wide_left, &wide_left, &events, 0),
            0.0,
            "both sides"
        );
        let nothing = game(Vec3A::new(0.0, 0.0, 93.15), &[(Team::Blue, Vec3A::ZERO)]);
        assert_eq!(r.value(&nothing, &nothing, &events, 0), 0.0);
    }

    #[test]
    fn the_punishing_one_can_go_below_zero() {
        let r: FastDribbleTowardsGoalPunish =
            serde_json::from_value(serde_json::json!({})).unwrap();
        let events = quiet(1);
        let away = carrying(Team::Blue, 0.0, 0.0, Vec3A::new(0.0, -6000.0, 0.0));
        let paid = r.value(&away, &away, &events, 0);
        assert!(paid < 0.0 && paid > -0.051);
        let toward = carrying(Team::Blue, 0.0, 0.0, Vec3A::new(0.0, 6000.0, 0.0));
        let plain = FastDribbleTowardsGoal {
            own_goal: false,
            max_ball_x: 3800.0,
            toward_scale: 0.25,
        };
        assert!(close(
            r.value(&toward, &toward, &events, 0),
            plain.value(&toward, &toward, &events, 0)
        ));
        let mut idle = away.clone();
        idle.ball.pos.z = 400.0;
        assert_eq!(r.value(&idle, &idle, &events, 0), 0.0);
    }

    #[test]
    fn listed_with_their_settings() {
        let find = |name: &str| {
            crate::custom::REWARDS
                .iter()
                .find(|i| i.name == name)
                .unwrap()
        };
        assert!(find("dribble").every_step && find("dribble").params.is_empty());
        let fast = find("fast_dribble_towards_goal");
        let names: Vec<_> = fast.params.iter().map(|p| p.name).collect();
        assert_eq!(names, ["own_goal", "max_ball_x", "toward_scale"]);
        assert!(fast.every_step && fast.params.iter().all(|p| p.optional));
        assert_eq!(find("fast_dribble_towards_goal_punish").params.len(), 2);
    }
}
