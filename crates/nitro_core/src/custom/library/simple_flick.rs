//! A simple flick reward with three adjustable parts, built from dribble_flick (dribble_cradle.rs): being in
//! the air with the ball on the roof and the flip still there, flipping from there into the ball, and the speed
//! the flick gave the ball. Unlike dribble_flick it needs no opponent, and it pays the flick only when the flip
//! really started from the flick position and touched the ball.
//! group: moves

use crate::custom::prelude::*;

/// Ball in the flick position: its centre at least this far above the car's centre along the car's own up
/// axis (uu; the roof is about 40 uu up, so a ball resting on it is about 130 uu up).
const MIN_HEIGHT: f32 = 90.0;

/// Pays three parts, each with its own setting. (1) Each step the car is in the air with its flip and the
/// ball on its roof: `position_reward` (at tick skip 8; scaled for other tick skips). (2) Once per flick,
/// when a flip that started within `flick_window` seconds of that position touches the ball within
/// `flick_window` seconds: `flick_touch_reward`. (3) With every touch of the flick (a flick can touch the
/// ball several times): `flick_speed_reward` for every 100 km/h the ball's speed rose above its best so far
/// (from its speed just before the flip), so the whole flick pays for its fastest ball once.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimpleFlick {
    /// Paid each step for being in the air with the flip and the ball on the roof; 0 turns it off.
    #[serde(default = "half")]
    pub position_reward: f32,
    /// Paid once when a flip from the flick position touches the ball; 0 turns it off.
    #[serde(default = "five")]
    pub flick_touch_reward: f32,
    /// Paid with the flick's touches for each 100 km/h of speed the ball gained; 0 turns it off.
    #[serde(default = "two")]
    pub flick_speed_reward: f32,
    /// The highest the ball's centre may be above the car's centre, along the car's up axis (uu).
    #[serde(default = "two_hundred")]
    pub max_height: f32,
    /// How far off the roof's centre line the ball's centre may be (uu).
    #[serde(default = "one_hundred_ten")]
    pub max_off_center: f32,
    /// Seconds allowed from the flick position to the flip, and from the flip to its touches.
    #[serde(default = "four_tenths")]
    pub flick_window: f32,
}

fn half() -> f32 {
    0.5
}

fn five() -> f32 {
    5.0
}

fn two() -> f32 {
    2.0
}

fn two_hundred() -> f32 {
    200.0
}

fn one_hundred_ten() -> f32 {
    110.0
}

fn four_tenths() -> f32 {
    0.4
}

/// Memory: seconds left since the car was last in the flick position with its flip ...
const ARMED: usize = 0;
/// ... seconds left for a flip from there to touch the ball (0: no flick under way) ...
const FLICKING: usize = 1;
/// ... the ball's best speed so far in the flick (from its speed just before the flip) ...
const SPEED_PAID: usize = 2;
/// ... and 1 once the flick's touch is paid.
const TOUCH_PAID: usize = 3;

impl SimpleFlick {
    /// The ball sits on the car's roof: above it along the car's up axis and near the roof's centre line.
    fn ball_on_roof(&self, car: &Body, ball: &Body) -> bool {
        let offset = ball.pos - car.pos;
        let up = car.rot.z_axis;
        let height = offset.dot(up);
        let off_center = (offset - up * height).length();
        (MIN_HEIGHT..=self.max_height).contains(&height) && off_center <= self.max_off_center
    }
}

impl Reward for SimpleFlick {
    fn memory(&self) -> usize {
        4
    }

    fn value_remembering(
        &self,
        prev: &GameSnapshot,
        cur: &GameSnapshot,
        events: &StepEvents,
        car: usize,
        memory: &mut [f32],
    ) -> f32 {
        let me = &cur.cars[car];
        if me.on_ground {
            memory.fill(0.0);
            return 0.0;
        }
        let dt = events.step_seconds;
        let mut pay = 0.0;
        let flip_started = me.has_flipped && !prev.cars[car].has_flipped;
        if flip_started && memory[ARMED] > 0.0 {
            memory[FLICKING] = self.flick_window;
            memory[SPEED_PAID] = prev.ball.vel.length();
            memory[TOUCH_PAID] = 0.0;
        }
        if memory[FLICKING] > 0.0 && events.cars[car].touched_ball {
            if memory[TOUCH_PAID] == 0.0 {
                pay += self.flick_touch_reward;
                memory[TOUCH_PAID] = 1.0;
            }
            let speed = cur.ball.vel.length();
            if speed > memory[SPEED_PAID] {
                pay += self.flick_speed_reward * (speed - memory[SPEED_PAID]) / kph(100.0);
                memory[SPEED_PAID] = speed;
            }
        }
        memory[FLICKING] = (memory[FLICKING] - dt).max(0.0);
        if me.can_flip && !me.has_flipped && self.ball_on_roof(&me.body, &cur.ball) {
            pay += self.position_reward * dt * 120.0 / 8.0;
            memory[ARMED] = self.flick_window;
        } else {
            memory[ARMED] = (memory[ARMED] - dt).max(0.0);
        }
        pay
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet, touched};

    /// A car of `team` in the air at 300 uu with the ball resting on its roof.
    fn in_position(team: Team) -> GameSnapshot {
        let car = Vec3A::new(0.0, 0.0, 300.0);
        let mut g = game(car + Vec3A::new(10.0, 20.0, 135.0), &[(team, car)]);
        g.cars[0].on_ground = false;
        g
    }

    fn reward() -> SimpleFlick {
        serde_json::from_value(serde_json::json!({})).unwrap()
    }

    #[test]
    fn pays_the_position_only_in_the_air_with_the_flip_and_the_ball_on_the_roof() {
        let r = reward();
        for team in [Team::Blue, Team::Orange] {
            let g = in_position(team);
            let mut m = [0.0; 4];
            assert_eq!(
                r.value_remembering(&g, &g, &quiet(1), 0, &mut m),
                0.5,
                "{team:?}"
            );
            let mut no_flip = g.clone();
            no_flip.cars[0].can_flip = false;
            let mut m = [0.0; 4];
            assert_eq!(
                r.value_remembering(&no_flip, &no_flip, &quiet(1), 0, &mut m),
                0.0
            );
            let mut grounded = g.clone();
            grounded.cars[0].on_ground = true;
            let mut m = [0.0; 4];
            assert_eq!(
                r.value_remembering(&grounded, &grounded, &quiet(1), 0, &mut m),
                0.0
            );
            let mut high = g.clone();
            high.ball.pos.z += 100.0;
            let mut m = [0.0; 4];
            assert_eq!(r.value_remembering(&high, &high, &quiet(1), 0, &mut m), 0.0);
            let mut beside = g.clone();
            beside.ball.pos.x += 150.0;
            let mut m = [0.0; 4];
            assert_eq!(
                r.value_remembering(&beside, &beside, &quiet(1), 0, &mut m),
                0.0
            );
        }
    }

    #[test]
    fn pays_the_flick_touch_and_the_speed_it_gave_once() {
        let r = reward();
        let held = in_position(Team::Blue);
        let mut m = [0.0; 4];
        r.value_remembering(&held, &held, &quiet(1), 0, &mut m);
        let mut flipped = held.clone();
        flipped.cars[0].has_flipped = true;
        flipped.cars[0].can_flip = false;
        flipped.ball.vel = Vec3A::new(0.0, kph(100.0), 0.0);
        let pay = r.value_remembering(&held, &flipped, &touched(quiet(1), 0), 0, &mut m);
        assert!(
            (pay - 7.0).abs() < 1e-4,
            "5 for the touch + 2 for 100 km/h: {pay}"
        );
        let again = r.value_remembering(&flipped, &flipped, &touched(quiet(1), 0), 0, &mut m);
        assert_eq!(
            again, 0.0,
            "a second touch at the same speed pays nothing more"
        );
        let mut faster = flipped.clone();
        faster.ball.vel = Vec3A::new(0.0, kph(150.0), 0.0);
        let more = r.value_remembering(&flipped, &faster, &touched(quiet(1), 0), 0, &mut m);
        assert!(
            (more - 1.0).abs() < 1e-4,
            "a later touch pays only the 50 km/h it added: {more}"
        );
        let mut slower = faster.clone();
        slower.ball.vel = Vec3A::new(0.0, kph(120.0), 0.0);
        let back = r.value_remembering(&faster, &slower, &touched(quiet(1), 0), 0, &mut m);
        assert_eq!(back, 0.0, "below the best so far: nothing");
    }

    #[test]
    fn a_flip_from_elsewhere_or_a_late_touch_pays_nothing() {
        let r = reward();
        let mut away = in_position(Team::Blue);
        away.ball.pos.z += 300.0;
        let mut flipped = away.clone();
        flipped.cars[0].has_flipped = true;
        flipped.cars[0].can_flip = false;
        let mut m = [0.0; 4];
        r.value_remembering(&away, &away, &quiet(1), 0, &mut m);
        assert_eq!(
            r.value_remembering(&away, &flipped, &touched(quiet(1), 0), 0, &mut m),
            0.0
        );
        let held = in_position(Team::Blue);
        let mut m = [0.0; 4];
        r.value_remembering(&held, &held, &quiet(1), 0, &mut m);
        r.value_remembering(&held, &flipped, &quiet(1), 0, &mut m);
        for _ in 0..6 {
            r.value_remembering(&flipped, &flipped, &quiet(1), 0, &mut m);
        }
        assert_eq!(
            r.value_remembering(&flipped, &flipped, &touched(quiet(1), 0), 0, &mut m),
            0.0
        );
    }

    #[test]
    fn each_part_has_its_own_setting() {
        let r: SimpleFlick = serde_json::from_value(serde_json::json!({
            "position_reward": 1.0, "flick_touch_reward": 0.0, "flick_speed_reward": 3.0
        }))
        .unwrap();
        let held = in_position(Team::Orange);
        let mut m = [0.0; 4];
        assert_eq!(r.value_remembering(&held, &held, &quiet(1), 0, &mut m), 1.0);
        let mut flipped = held.clone();
        flipped.cars[0].has_flipped = true;
        flipped.cars[0].can_flip = false;
        flipped.ball.vel = Vec3A::new(0.0, kph(50.0), 0.0);
        let pay = r.value_remembering(&held, &flipped, &touched(quiet(1), 0), 0, &mut m);
        assert!((pay - 1.5).abs() < 1e-4, "{pay}");
    }
}
