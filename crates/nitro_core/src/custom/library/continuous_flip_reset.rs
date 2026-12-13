//! Flip resets: getting the wheels onto the ball upside down (ContinuousFlipResetReward), the reset itself
//! (FlipResetEventReward), and a shot with the regained flip (ResetShotReward).
//! From community GigaLearn bots' rewards (their CommonRewards.h), whose author let them be used (CREDITS.md).
//! Changed: nothing (ResetShot's missing arena check is not needed here; its reset tick is kept as the time
//! since).

use crate::custom::prelude::*;

/// The car regained a jump or flip while it was in the air on the step before.
fn got_reset(before: &CarSnapshot, now: &CarSnapshot) -> bool {
    !before.on_ground && now.can_flip && !before.can_flip
}

/// The car used its flip (not a jump) on a step it touched the ball in the air.
fn flip_used_on_touch(before: &CarSnapshot, now: &CarSnapshot, touched: bool) -> bool {
    touched && !now.on_ground && !now.has_jumped && before.can_flip && !now.can_flip
}

/// Every step the car flies upside down without a flip, at least `min_height` up, within `max_dist` of the
/// ball and closing on it: the smallest of its closing speed (share of 2300 uu/s), how squarely its wheels
/// face the ball and how near it is, 0 to 1. 0 otherwise.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContinuousFlipReset {
    /// The car at least this high (uu).
    #[serde(default = "min_height")]
    pub min_height: f32,
    /// The ball within this distance (uu); nearer pays more.
    #[serde(default = "continuous_max_dist")]
    pub max_dist: f32,
}

fn min_height() -> f32 {
    150.0
}

fn continuous_max_dist() -> f32 {
    300.0
}

impl Reward for ContinuousFlipReset {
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
        let (pos, up) = (me.body.pos, me.body.up());
        if me.on_ground || me.can_flip || pos.z < self.min_height || up.z >= 0.0 {
            return 0.0;
        }
        let dist = pos.distance(cur.ball.pos);
        if dist > self.max_dist {
            return 0.0;
        }
        let to_ball = (cur.ball.pos - pos).normalize_or_zero();
        let closing = (me.body.vel - cur.ball.vel).dot(to_ball);
        if closing <= 0.0 {
            return 0.0;
        }
        let speed = (closing / CAR_MAX_SPEED).clamp(0.0, 1.0);
        let wheels = ((-up).dot(to_ball) + 1.0) / 2.0;
        let near = if self.max_dist > 0.0 {
            1.0 - (dist / self.max_dist).clamp(0.0, 1.0)
        } else {
            0.0
        };
        speed.min(wheels).min(near)
    }
}

/// 1 on the step the car regains its flip in the air above `min_height`, upside down (its up axis lower than
/// `min_up_z`) and within `max_dist` of the ball: a flip reset. 0 otherwise.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlipResetEvent {
    /// The car higher than this (uu).
    #[serde(default = "min_height")]
    pub min_height: f32,
    /// The ball nearer than this (uu).
    #[serde(default = "event_max_dist")]
    pub max_dist: f32,
    /// The car's up axis pointing at least this far down (−1 = straight down).
    #[serde(default = "min_up_z")]
    pub min_up_z: f32,
}

fn event_max_dist() -> f32 {
    150.0
}

fn min_up_z() -> f32 {
    -0.7
}

impl Reward for FlipResetEvent {
    fn value(
        &self,
        prev: &GameSnapshot,
        cur: &GameSnapshot,
        _events: &StepEvents,
        car: usize,
    ) -> f32 {
        let me = &cur.cars[car];
        let reset = got_reset(&prev.cars[car], me)
            && me.body.pos.z > self.min_height
            && me.body.up().z < self.min_up_z
            && me.body.pos.distance(cur.ball.pos) < self.max_dist;
        if reset { 1.0 } else { 0.0 }
    }
}

/// On a touch made with a flip the car regained in the air (any regained flip, landing excepted): the ball's
/// change of speed plus its speed, over 8300 uu/s, times 1 + ln(1 + seconds the flip was held). Landing first
/// forfeits it. 0 otherwise.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResetShot {
    // no settings
}

impl Reward for ResetShot {
    /// Holding a regained flip (0/1), and the seconds since it was regained.
    fn memory(&self) -> usize {
        2
    }

    fn value_remembering(
        &self,
        prev: &GameSnapshot,
        cur: &GameSnapshot,
        events: &StepEvents,
        car: usize,
        memory: &mut [f32],
    ) -> f32 {
        let (before, now) = (&prev.cars[car], &cur.cars[car]);
        if memory[0] > 0.5 {
            memory[1] += events.step_seconds;
        }
        if got_reset(before, now) {
            memory[0] = 1.0;
            memory[1] = 0.0;
        }
        if memory[0] < 0.5 {
            return 0.0;
        }
        if flip_used_on_touch(before, now, events.cars[car].touched_ball) {
            let hit = (cur.ball.vel - prev.ball.vel).length();
            let base = (hit + cur.ball.vel.length()) / (CAR_MAX_SPEED + BALL_MAX_SPEED);
            let held = 1.0 + memory[1].ln_1p();
            memory.fill(0.0);
            return base * held;
        }
        if now.on_ground {
            memory.fill(0.0);
        }
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet, touched};

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    /// Upside down (wheels up), facing +x.
    const UPSIDE_DOWN: Mat3A = Mat3A::from_cols(Vec3A::X, Vec3A::NEG_Y, Vec3A::NEG_Z);

    /// A car of `team` 100 uu under the ball, 800 uu up, upside down, rising at it at 1150 uu/s, no flip.
    fn under_ball(team: Team) -> GameSnapshot {
        let sign = if team == Team::Blue { 1.0 } else { -1.0 };
        let mut g = game(
            Vec3A::new(0.0, 2000.0 * sign, 900.0),
            &[(team, Vec3A::new(0.0, 2000.0 * sign, 800.0))],
        );
        let me = &mut g.cars[0];
        me.on_ground = false;
        me.can_flip = false;
        me.has_jumped = true;
        me.body.rot = UPSIDE_DOWN;
        me.body.vel = Vec3A::new(0.0, 0.0, 1150.0);
        g
    }

    #[test]
    fn continuous_pays_the_weakest_of_speed_aim_and_nearness() {
        let r: ContinuousFlipReset = serde_json::from_value(serde_json::json!({})).unwrap();
        let events = quiet(1);
        for team in [Team::Blue, Team::Orange] {
            let g = under_ball(team);
            // Speed 0.5, wheels squarely at the ball 1, nearness 1 − 100/300.
            assert!(close(r.value(&g, &g, &events, 0), 0.5), "{team:?}");
        }
        let mut fast = under_ball(Team::Blue);
        fast.cars[0].body.vel.z = 2300.0;
        assert!(close(r.value(&fast, &fast, &events, 0), 2.0 / 3.0));
        let mut flip = under_ball(Team::Blue);
        flip.cars[0].can_flip = true;
        assert_eq!(r.value(&flip, &flip, &events, 0), 0.0);
        let mut upright = under_ball(Team::Blue);
        upright.cars[0].body.rot = Mat3A::IDENTITY;
        assert_eq!(r.value(&upright, &upright, &events, 0), 0.0);
        let mut away = under_ball(Team::Blue);
        away.cars[0].body.vel.z = -100.0;
        assert_eq!(r.value(&away, &away, &events, 0), 0.0);
        let mut far = under_ball(Team::Blue);
        far.ball.pos.z = 1200.0;
        assert_eq!(r.value(&far, &far, &events, 0), 0.0);
    }

    #[test]
    fn the_reset_itself_pays_once() {
        let r: FlipResetEvent = serde_json::from_value(serde_json::json!({})).unwrap();
        let events = quiet(1);
        let prev = under_ball(Team::Orange);
        let mut cur = prev.clone();
        cur.cars[0].can_flip = true;
        assert_eq!(r.value(&prev, &cur, &events, 0), 1.0);
        assert_eq!(r.value(&cur, &cur, &events, 0), 0.0, "already had it");
        let mut landing = prev.clone();
        landing.cars[0].body.pos.z = 100.0;
        let mut landed = landing.clone();
        landed.cars[0].can_flip = true;
        assert_eq!(r.value(&landing, &landed, &events, 0), 0.0, "too low");
        let mut wide = cur.clone();
        wide.ball.pos.x = 200.0;
        assert_eq!(r.value(&prev, &wide, &events, 0), 0.0);
    }

    #[test]
    fn a_shot_with_the_reset_pays_more_the_longer_it_was_held() {
        let r: ResetShot = serde_json::from_value(serde_json::json!({})).unwrap();
        let events = quiet(1);
        let mut memory = [0.0, 0.0];
        let without = under_ball(Team::Blue);
        let mut with = without.clone();
        with.cars[0].can_flip = true;
        with.cars[0].has_jumped = false;
        assert_eq!(
            r.value_remembering(&without, &with, &events, 0, &mut memory),
            0.0
        );
        assert_eq!(memory, [1.0, 0.0]);
        for _ in 0..14 {
            assert_eq!(
                r.value_remembering(&with, &with, &events, 0, &mut memory),
                0.0
            );
        }
        assert!(close(memory[1], 14.0 / 15.0), "14 steps of 8 ticks held");
        let mut shot = with.clone();
        shot.cars[0].can_flip = false;
        shot.ball.vel = Vec3A::new(0.0, 2000.0, 0.0);
        let mut before = with.clone();
        before.ball.vel = Vec3A::new(0.0, -2150.0, 0.0);
        let paid = r.value_remembering(&before, &shot, &touched(quiet(1), 0), 0, &mut memory);
        // Held 15 steps of 8 ticks by the shot: one second.
        let expected = (4150.0 + 2000.0) / 8300.0 * (1.0 + 2.0f32.ln());
        assert!(close(paid, expected), "{paid} {expected}");
        assert_eq!(memory, [0.0, 0.0], "used up");
        assert_eq!(
            r.value_remembering(&before, &shot, &touched(quiet(1), 0), 0, &mut memory),
            0.0
        );
    }

    #[test]
    fn landing_forfeits_the_reset_and_a_jump_is_no_flip() {
        let r = ResetShot {};
        let events = quiet(1);
        let without = under_ball(Team::Orange);
        let mut with = without.clone();
        with.cars[0].can_flip = true;
        with.cars[0].has_jumped = false;
        let mut memory = [0.0, 0.0];
        r.value_remembering(&without, &with, &events, 0, &mut memory);
        let mut jumped = with.clone();
        jumped.cars[0].can_flip = false;
        jumped.cars[0].has_jumped = true;
        assert_eq!(
            r.value_remembering(&with, &jumped, &touched(quiet(1), 0), 0, &mut memory),
            0.0
        );
        assert_eq!(memory[0], 1.0, "still held");
        let mut ground = with.clone();
        ground.cars[0].on_ground = true;
        r.value_remembering(&with, &ground, &events, 0, &mut memory);
        assert_eq!(memory, [0.0, 0.0]);
        let mut shot = with.clone();
        shot.cars[0].can_flip = false;
        assert_eq!(
            r.value_remembering(&with, &shot, &touched(quiet(1), 0), 0, &mut memory),
            0.0,
            "nothing held any more"
        );
    }
}
