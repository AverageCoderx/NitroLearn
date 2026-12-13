//! Flip resets that threaten the opponents' net (GeometryGatedFlipResetReward.h of a community GigaLearn bot,
//! whose author let it be used; CREDITS.md): getting under a high ball upside down, the reset there, the shot
//! with it, and ThreateningFlipResetRewardPackage, which pays the three with its weights 2, 20 and 100.
//! Changed: nothing (the reset's tick is kept as the time since it).

use crate::custom::prelude::*;

/// The source's field half-length and crossbar height (uu).
const FIELD_LENGTH: f32 = 5120.0;
const CROSSBAR_HEIGHT: f32 = 640.0;

/// How far the ball is into the opponents' half: −1 at the own goal line, 1 at theirs.
fn progress(team: Team, ball: Vec3A) -> f32 {
    ball.y * attack_sign(team) / FIELD_LENGTH
}

/// The car regained a jump or flip while it was in the air on the step before.
fn got_reset(before: &CarSnapshot, now: &CarSnapshot) -> bool {
    !before.on_ground && now.can_flip && !before.can_flip
}

/// Every step the car flies upside down without a flip (20+ boost) close under a high ball that is not deep
/// in its own half, and closes on it: the smallest of its closing speed, how squarely its wheels face the
/// ball and how near it is (0 to 1), ×1 to 1.2 for being about 100 uu under it, ×1 to 1.5 for a higher ball.
/// 0 to 1.8.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeometryGatedContinuousReset {
    /// The ball at least this high (uu).
    #[serde(default = "min_ball_height")]
    pub min_ball_height: f32,
    /// The car at least this high (uu).
    #[serde(default = "continuous_min_car_height")]
    pub min_car_height: f32,
    /// The car at most this far above the ball's centre (uu).
    #[serde(default = "max_car_above_ball")]
    pub max_car_above_ball: f32,
    /// The car at most this far below the ball's centre (uu).
    #[serde(default = "max_car_below_ball")]
    pub max_car_below_ball: f32,
    /// The ball within this distance (uu); nearer pays more.
    #[serde(default = "continuous_max_dist")]
    pub max_dist: f32,
    /// The ball at least this far into the opponents' half (−1 own goal line to 1 theirs).
    #[serde(default = "continuous_min_threat_progress")]
    pub min_threat_progress: f32,
}

fn min_ball_height() -> f32 {
    500.0
}

fn continuous_min_car_height() -> f32 {
    250.0
}

fn max_car_above_ball() -> f32 {
    50.0
}

fn max_car_below_ball() -> f32 {
    400.0
}

fn continuous_max_dist() -> f32 {
    350.0
}

fn continuous_min_threat_progress() -> f32 {
    -0.2
}

impl Reward for GeometryGatedContinuousReset {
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
        let (pos, up, ball) = (me.body.pos, me.body.up(), cur.ball.pos);
        if me.on_ground || me.can_flip || me.boost < 20.0 {
            return 0.0;
        }
        if ball.z < self.min_ball_height || pos.z < self.min_car_height {
            return 0.0;
        }
        let under = ball.z - pos.z;
        if under < -self.max_car_above_ball || under > self.max_car_below_ball || up.z >= 0.0 {
            return 0.0;
        }
        let dist = pos.distance(ball);
        if dist > self.max_dist || progress(me.team, ball) < self.min_threat_progress {
            return 0.0;
        }
        let to_ball = (ball - pos).normalize_or_zero();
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
        let mut reward = speed.min(wheels).min(near);
        let height_score = 1.0 - ((under - 100.0).abs() / 200.0).clamp(0.0, 0.5);
        reward *= 0.8 + 0.4 * height_score;
        reward *= 1.0 + ((ball.z - self.min_ball_height) / 800.0).clamp(0.0, 0.5);
        reward
    }
}

/// On the step the car regains its flip in the air, upside down and close to a high ball in the opponents'
/// half: (1 + how far into their half) × (1 to 1.5 for the ball's height), 1.15 to about 3. 0 otherwise.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThreateningResetEvent {
    /// The ball at least this high (uu).
    #[serde(default = "min_ball_height")]
    pub min_ball_height: f32,
    /// The car at least this high (uu).
    #[serde(default = "event_min_car_height")]
    pub min_car_height: f32,
    /// The ball within this distance (uu).
    #[serde(default = "event_max_dist")]
    pub max_dist: f32,
    /// The car's up axis at most this (−1 = wheels straight up).
    #[serde(default = "min_up_z")]
    pub min_up_z: f32,
    /// The ball at least this far into the opponents' half (0 halfway line, 1 their goal line).
    #[serde(default = "event_min_threat_progress")]
    pub min_threat_progress: f32,
}

fn event_min_car_height() -> f32 {
    350.0
}

fn event_max_dist() -> f32 {
    180.0
}

fn min_up_z() -> f32 {
    -0.65
}

fn event_min_threat_progress() -> f32 {
    0.15
}

impl Reward for ThreateningResetEvent {
    fn value(
        &self,
        prev: &GameSnapshot,
        cur: &GameSnapshot,
        _events: &StepEvents,
        car: usize,
    ) -> f32 {
        let me = &cur.cars[car];
        let (pos, ball) = (me.body.pos, cur.ball.pos);
        let reset = got_reset(&prev.cars[car], me)
            && ball.z >= self.min_ball_height
            && pos.z >= self.min_car_height
            && me.body.up().z <= self.min_up_z
            && pos.distance(ball) <= self.max_dist;
        let ahead = progress(me.team, ball);
        if !reset || ahead < self.min_threat_progress {
            return 0.0;
        }
        let height = ((ball.z - self.min_ball_height) / 800.0).clamp(0.0, 1.0);
        (1.0 + ahead) * (1.0 + 0.5 * height)
    }
}

/// After a reset in the air with the ball high in the opponents' half: on a touch with that flip within
/// `max_ticks_to_use` ticks, (1 + 2 × how straight the ball heads at their goal) × its speed and the hit's
/// strength × how far into their half × (0.7 to 1 for using it sooner), about 0.5 to 7.2; `wrong_way_penalty`
/// when the ball heads well away. Landing first pays `wasted_penalty`. 0 otherwise.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThreateningResetShot {
    /// The flip pays only when used within this many ticks of the reset (120 a second).
    #[serde(default = "max_ticks_to_use")]
    pub max_ticks_to_use: f32,
    /// A reset counts only with the ball at least this far into the opponents' half (the package: 0.075).
    #[serde(default = "shot_min_threat_progress")]
    pub min_threat_progress: f32,
    /// Paid when the shot sends the ball away from their goal.
    #[serde(default = "wrong_way_penalty")]
    pub wrong_way_penalty: f32,
    /// Paid when the car lands before using the reset.
    #[serde(default = "wasted_penalty")]
    pub wasted_penalty: f32,
}

fn max_ticks_to_use() -> f32 {
    300.0
}

fn shot_min_threat_progress() -> f32 {
    0.1
}

fn wrong_way_penalty() -> f32 {
    -0.3
}

fn wasted_penalty() -> f32 {
    -0.1
}

impl ThreateningResetShot {
    /// `memory`: holding a reset (0/1), and the seconds since it.
    fn shot(
        &self,
        prev: &GameSnapshot,
        cur: &GameSnapshot,
        events: &StepEvents,
        car: usize,
        memory: &mut [f32],
    ) -> f32 {
        let (before, now) = (&prev.cars[car], &cur.cars[car]);
        let ball = cur.ball.pos;
        if memory[0] > 0.5 {
            memory[1] += events.step_seconds;
        }
        if got_reset(before, now)
            && ball.z > 450.0
            && now.body.pos.z > 300.0
            && progress(now.team, ball) >= self.min_threat_progress
        {
            memory[0] = 1.0;
            memory[1] = 0.0;
        }
        if memory[0] < 0.5 {
            return 0.0;
        }
        let ticks = (memory[1] / TICK_SECONDS).round();
        let used = events.cars[car].touched_ball
            && !now.on_ground
            && !now.has_jumped
            && before.can_flip
            && !now.can_flip;
        if used {
            let mut reward = 0.0;
            if ticks <= self.max_ticks_to_use {
                let goal = Vec3A::new(
                    0.0,
                    attack_sign(now.team) * FIELD_LENGTH,
                    CROSSBAR_HEIGHT / 2.0,
                );
                let vel = cur.ball.vel;
                let aim = vel
                    .normalize_or_zero()
                    .dot((goal - ball).normalize_or_zero());
                let speed = (vel.length() / BALL_MAX_SPEED).clamp(0.0, 1.0);
                let force = ((vel - prev.ball.vel).length() / BALL_MAX_SPEED).clamp(0.0, 1.0);
                if aim > 0.0 {
                    let soon = if self.max_ticks_to_use > 0.0 {
                        1.0 - ticks / self.max_ticks_to_use
                    } else {
                        1.0
                    };
                    reward = (1.0 + 2.0 * aim)
                        * (0.5 + 0.5 * (speed + force))
                        * (1.0 + progress(now.team, ball))
                        * (0.7 + 0.3 * soon);
                } else if aim < -0.25 {
                    reward = self.wrong_way_penalty;
                }
            }
            memory.fill(0.0);
            return reward;
        }
        if now.on_ground {
            memory.fill(0.0);
            return self.wasted_penalty;
        }
        if ticks > self.max_ticks_to_use * 1.5 {
            memory.fill(0.0);
        }
        0.0
    }
}

impl Reward for ThreateningResetShot {
    /// Holding a reset (0/1), and the seconds since it.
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
        self.shot(prev, cur, events, car, memory)
    }
}

/// The package of the three: `continuous_weight` × GeometryGatedContinuousReset + `event_weight` ×
/// ThreateningResetEvent + `shot_weight` × ThreateningResetShot, each made from the settings below as the
/// source's package makes them. Paid as one reward, with no tick-skip scaling of its every-step part.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThreateningFlipResetPackage {
    /// Weight of getting under the ball (the source's comment: 1 by default before).
    #[serde(default = "continuous_weight")]
    pub continuous_weight: f32,
    /// Weight of the reset (10 by default before).
    #[serde(default = "event_weight")]
    pub event_weight: f32,
    /// Weight of the shot (50 by default before).
    #[serde(default = "shot_weight")]
    pub shot_weight: f32,
    /// The ball at least this high, for getting under it and for the reset (uu).
    #[serde(default = "min_ball_height")]
    pub min_ball_height: f32,
    /// The car at least this high to get under the ball; 100 uu more for the reset (uu).
    #[serde(default = "continuous_min_car_height")]
    pub min_car_height: f32,
    /// The ball within this distance while getting under it (uu).
    #[serde(default = "continuous_max_dist")]
    pub cont_max_dist: f32,
    /// The ball within this distance at the reset (uu).
    #[serde(default = "event_max_dist")]
    pub event_max_dist: f32,
    /// How far into the opponents' half a reset must be (half of it for the shot).
    #[serde(default = "event_min_threat_progress")]
    pub min_threat_progress: f32,
    /// The shot pays within this many ticks of the reset.
    #[serde(default = "max_ticks_to_use")]
    pub max_ticks_to_use: f32,
}

fn continuous_weight() -> f32 {
    2.0
}

fn event_weight() -> f32 {
    20.0
}

fn shot_weight() -> f32 {
    100.0
}

impl Reward for ThreateningFlipResetPackage {
    /// The shot part's: holding a reset (0/1), and the seconds since it.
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
        let continuous = GeometryGatedContinuousReset {
            min_ball_height: self.min_ball_height,
            min_car_height: self.min_car_height,
            max_car_above_ball: 50.0,
            max_car_below_ball: 400.0,
            max_dist: self.cont_max_dist,
            min_threat_progress: -0.2,
        };
        let event = ThreateningResetEvent {
            min_ball_height: self.min_ball_height,
            min_car_height: self.min_car_height + 100.0,
            max_dist: self.event_max_dist,
            min_up_z: -0.65,
            min_threat_progress: self.min_threat_progress,
        };
        let shot = ThreateningResetShot {
            max_ticks_to_use: self.max_ticks_to_use,
            min_threat_progress: self.min_threat_progress * 0.5,
            wrong_way_penalty: -0.3,
            wasted_penalty: -0.1,
        };
        self.continuous_weight * continuous.value(prev, cur, events, car)
            + self.event_weight * event.value(prev, cur, events, car)
            + self.shot_weight * shot.shot(prev, cur, events, car, memory)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet, touched};

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    /// Upside down (wheels up), facing +x.
    const UPSIDE_DOWN: Mat3A = Mat3A::from_cols(Vec3A::X, Vec3A::NEG_Y, Vec3A::NEG_Z);

    /// A car of `team` 100 uu under the ball, which is 900 uu up and 2560 uu into the opponents' half
    /// (progress 0.5); upside down, rising at it at 1150 uu/s, no flip, 33 boost.
    fn under_ball(team: Team) -> GameSnapshot {
        let y = 2560.0 * attack_sign(team);
        let mut g = game(
            Vec3A::new(0.0, y, 900.0),
            &[(team, Vec3A::new(0.0, y, 800.0))],
        );
        let me = &mut g.cars[0];
        me.on_ground = false;
        me.can_flip = false;
        me.has_jumped = true;
        me.body.rot = UPSIDE_DOWN;
        me.body.vel = Vec3A::new(0.0, 0.0, 1150.0);
        g
    }

    fn reset_of(g: &GameSnapshot) -> GameSnapshot {
        let mut after = g.clone();
        after.cars[0].can_flip = true;
        after.cars[0].has_jumped = false;
        after
    }

    #[test]
    fn continuous_pays_getting_under_a_high_threatening_ball() {
        let r: GeometryGatedContinuousReset =
            serde_json::from_value(serde_json::json!({})).unwrap();
        let events = quiet(1);
        // min(0.5, 1, 1 − 100/350) = 0.5; 100 under: ×1.2; ball 400 above the minimum: ×1.5.
        for team in [Team::Blue, Team::Orange] {
            let g = under_ball(team);
            assert!(
                close(r.value(&g, &g, &events, 0), 0.5 * 1.2 * 1.5),
                "{team:?}"
            );
        }
        let mut no_boost = under_ball(Team::Blue);
        no_boost.cars[0].boost = 10.0;
        assert_eq!(r.value(&no_boost, &no_boost, &events, 0), 0.0);
        let mut low = under_ball(Team::Blue);
        low.ball.pos.z = 450.0;
        low.cars[0].body.pos.z = 350.0;
        assert_eq!(r.value(&low, &low, &events, 0), 0.0);
        let mut own_half = under_ball(Team::Blue);
        own_half.ball.pos.y = -2000.0;
        own_half.cars[0].body.pos.y = -2000.0;
        assert_eq!(r.value(&own_half, &own_half, &events, 0), 0.0);
        let mut above = under_ball(Team::Blue);
        above.cars[0].body.pos.z = 1000.0;
        assert_eq!(r.value(&above, &above, &events, 0), 0.0);
    }

    #[test]
    fn the_reset_pays_more_further_in_and_higher() {
        let r: ThreateningResetEvent = serde_json::from_value(serde_json::json!({})).unwrap();
        let events = quiet(1);
        for team in [Team::Blue, Team::Orange] {
            let prev = under_ball(team);
            let cur = reset_of(&prev);
            // Progress 0.5; ball 400 above the minimum: ×(1 + 0.5 × 0.5).
            assert!(
                close(r.value(&prev, &cur, &events, 0), 1.5 * 1.25),
                "{team:?}"
            );
            assert_eq!(r.value(&cur, &cur, &events, 0), 0.0, "no new reset");
        }
        let mut near_own = under_ball(Team::Blue);
        near_own.ball.pos.y = 500.0;
        near_own.cars[0].body.pos.y = 500.0;
        assert_eq!(r.value(&near_own, &reset_of(&near_own), &events, 0), 0.0);
    }

    #[test]
    fn the_shot_pays_toward_their_goal_and_landing_wastes_it() {
        let r: ThreateningResetShot = serde_json::from_value(serde_json::json!({})).unwrap();
        let events = quiet(1);
        for team in [Team::Blue, Team::Orange] {
            let prev = under_ball(team);
            let held = reset_of(&prev);
            let mut memory = [0.0, 0.0];
            assert_eq!(
                r.value_remembering(&prev, &held, &events, 0, &mut memory),
                0.0
            );
            assert_eq!(memory, [1.0, 0.0]);
            // 15 steps later (120 ticks of 300), a flip into the ball sends it straight at their goal.
            for _ in 0..14 {
                r.value_remembering(&held, &held, &events, 0, &mut memory);
            }
            let mut shot = held.clone();
            shot.cars[0].can_flip = false;
            let goal = Vec3A::new(0.0, attack_sign(team) * 5120.0, 320.0);
            shot.ball.vel = (goal - shot.ball.pos).normalize() * 3000.0;
            let paid = r.value_remembering(&held, &shot, &touched(quiet(1), 0), 0, &mut memory);
            let expected =
                3.0 * (0.5 + 0.5 * (0.5 + 0.5)) * 1.5 * (0.7 + 0.3 * (1.0 - 120.0 / 300.0));
            assert!(close(paid, expected), "{team:?}: {paid} {expected}");
            assert_eq!(memory, [0.0, 0.0]);
        }
        let prev = under_ball(Team::Blue);
        let held = reset_of(&prev);
        let mut memory = [0.0, 0.0];
        r.value_remembering(&prev, &held, &events, 0, &mut memory);
        let mut back = held.clone();
        back.cars[0].can_flip = false;
        back.ball.vel = Vec3A::new(0.0, -3000.0, 0.0);
        let wrong = r.value_remembering(&held, &back, &touched(quiet(1), 0), 0, &mut memory);
        assert!(close(wrong, -0.3));
        r.value_remembering(&prev, &held, &events, 0, &mut memory);
        let mut landed = held.clone();
        landed.cars[0].on_ground = true;
        assert!(close(
            r.value_remembering(&held, &landed, &events, 0, &mut memory),
            -0.1
        ));
        assert_eq!(memory, [0.0, 0.0]);
        // Held too long: forgotten after 450 ticks.
        r.value_remembering(&prev, &held, &events, 0, &mut memory);
        for _ in 0..57 {
            r.value_remembering(&held, &held, &events, 0, &mut memory);
        }
        assert_eq!(memory, [0.0, 0.0], "{memory:?}");
        let mut fresh = [0.0, 0.0];
        assert_eq!(
            r.value_remembering(&held, &landed, &events, 0, &mut fresh),
            0.0
        );
    }

    #[test]
    fn the_package_is_its_three_parts_with_its_weights() {
        let r: ThreateningFlipResetPackage = serde_json::from_value(serde_json::json!({})).unwrap();
        let continuous: GeometryGatedContinuousReset =
            serde_json::from_value(serde_json::json!({})).unwrap();
        let event: ThreateningResetEvent = serde_json::from_value(serde_json::json!({})).unwrap();
        let shot: ThreateningResetShot =
            serde_json::from_value(serde_json::json!({ "min_threat_progress": 0.075 })).unwrap();
        let events = quiet(1);
        let approach = under_ball(Team::Orange);
        let mut memory = [0.0, 0.0];
        assert!(close(
            r.value_remembering(&approach, &approach, &events, 0, &mut memory),
            2.0 * continuous.value(&approach, &approach, &events, 0)
        ));
        let reset = reset_of(&approach);
        let (mut a, mut b) = ([0.0, 0.0], [0.0, 0.0]);
        let package = r.value_remembering(&approach, &reset, &events, 0, &mut a);
        let parts = 2.0 * continuous.value(&approach, &reset, &events, 0)
            + 20.0 * event.value(&approach, &reset, &events, 0)
            + 100.0 * shot.value_remembering(&approach, &reset, &events, 0, &mut b);
        assert!(close(package, parts) && package > 30.0, "{package}");
        let mut landed = reset.clone();
        landed.cars[0].on_ground = true;
        assert!(close(
            r.value_remembering(&reset, &landed, &events, 0, &mut a),
            -10.0
        ));
        assert_eq!(a, [0.0, 0.0]);
    }
}
