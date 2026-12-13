//! Human-style air dribbles: separate touches on a ball kept in the air by a car kept in the air, paid for
//! hit strength, height, aim at the net and distance carried, more with each touch; between touches, flying
//! at the ball and air rolling toward the net. From a HumanAirDribbleReward written for GigaLearn (CREDITS.md).
//! HumanAirDribbleFixed pays those two between-touch terms only once the play has started (its first touch)
//! and while the car is near the ball, so they cannot be earned away from the ball.
//! Changed: nothing in HumanAirDribble by default (as in the source, its 40 uu "wheels on the ball" gap test
//! cannot fail once the ball is on the wheels' side, and it uses GigaLearn's ball radius, 92.75).
//! `aim_at_goal` (as air_dribble's) pays the distance part only for the ball getting closer to the opponents'
//! goal; on by default in HumanAirDribbleFixed, off in HumanAirDribble.

use crate::custom::prelude::*;

use crate::custom::library::aerial_kit::RLGYM_BALL_RADIUS;

// This car's numbers in `memory`, all 0 when a play starts.
const TOUCHES: usize = 0; // touches paid so far
const IN_TOUCH: usize = 1; // 1 while touching on consecutive steps
const LAST_TOUCH: usize = 2; // 2, 3, 4: the ball's position at the last fresh touch
const LAST_TOUCH_SET: usize = 5;
const LAST_VEL: usize = 6; // 6, 7, 8: the ball's velocity at the end of the step before
const LAST_VEL_SET: usize = 9;
const MEMORY: usize = 10;

fn vec_at(memory: &[f32], at: usize) -> Vec3A {
    Vec3A::new(memory[at], memory[at + 1], memory[at + 2])
}

fn set_vec(memory: &mut [f32], at: usize, v: Vec3A) {
    memory[at..at + 3].copy_from_slice(&[v.x, v.y, v.z]);
}

/// How far (uu, across the floor) `p` is from the opponents' goal centre; past the goal line counts as on it
/// (as air_dribble's aim_at_goal measures it).
fn goal_distance(team: Team, p: Vec3A) -> f32 {
    p.x.hypot((GOAL_LINE_Y - p.y * attack_sign(team)).max(0.0))
}

/// The source's maths. `near`: with HumanAirDribbleFixed, how close (uu) the car must be to the ball for the
/// between-touch terms, which then also wait for the play's first touch.
fn pay(
    r: &HumanAirDribble,
    near: Option<f32>,
    cur: &GameSnapshot,
    events: &StepEvents,
    car: usize,
    memory: &mut [f32],
) -> f32 {
    let me = &cur.cars[car];
    let ball = &cur.ball;
    let height_on_wheels = (ball.pos - me.body.pos).dot(me.body.up());
    let wheels_on_ball =
        me.on_ground && height_on_wheels < 0.0 && height_on_wheels - RLGYM_BALL_RADIUS < 40.0;
    let ball_air = ball.pos.z > RLGYM_BALL_RADIUS + 30.0;
    let player_air = !me.on_ground || wheels_on_ball;
    if !ball_air || !player_air {
        memory.fill(0.0);
        return 0.0;
    }

    let touching = events.cars[car].touched_ball && events.last_touch == Some(car);
    let fresh_touch = touching && memory[IN_TOUCH] == 0.0;
    memory[IN_TOUCH] = f32::from(u8::from(touching));
    let target = attack_net_back(me.team);

    let mut reward = 0.0;
    if fresh_touch {
        if memory[LAST_TOUCH_SET] != 0.0 {
            let last = vec_at(memory, LAST_TOUCH);
            let travel = if r.aim_at_goal {
                goal_distance(me.team, last) - goal_distance(me.team, ball.pos)
            } else {
                ball.pos.distance(last)
            };
            reward += r.travel_scale * (travel / r.max_travel_dist).clamp(0.0, 1.0);
        }
        if memory[TOUCHES] < r.max_touches as f32 {
            let force = if memory[LAST_VEL_SET] != 0.0 {
                (ball.vel.distance(vec_at(memory, LAST_VEL)) / r.max_hit_force).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let height = (ball.pos.z / CEILING_Z).clamp(0.0, 1.0);
            let speed = ball.vel.length();
            let aim = if speed > 1.0 {
                (ball.vel / speed)
                    .dot((target - ball.pos).normalize_or_zero())
                    .clamp(0.0, 1.0)
            } else {
                0.0
            };
            let base = r.hit_force_scale * force + r.height_scale * height + r.vel_goal_scale * aim;
            reward += base * r.touch_multiplier.powf(memory[TOUCHES]);
            memory[TOUCHES] += 1.0;
        }
        set_vec(memory, LAST_TOUCH, ball.pos);
        memory[LAST_TOUCH_SET] = 1.0;
    }

    let to_ball = ball.pos - me.body.pos;
    let dist = to_ball.length();
    let between = near.is_none_or(|near| memory[LAST_TOUCH_SET] != 0.0 && dist <= near);
    if !touching && between && dist > 1.0 {
        let closing = me.body.vel.dot(to_ball / dist);
        reward += r.closing_scale * (closing / CAR_MAX_SPEED).clamp(0.0, 1.0);
    }
    if events.detail(car).controls.roll.abs() >= r.air_roll_min_input && between {
        let to_goal = target - me.body.pos;
        let length = to_goal.length();
        if length > 1.0 {
            let toward = me.body.vel.dot(to_goal / length);
            reward += r.air_roll_scale * (toward / CAR_MAX_SPEED).clamp(0.0, 1.0);
        }
    }

    set_vec(memory, LAST_VEL, ball.vel);
    memory[LAST_VEL_SET] = 1.0;
    reward
}

fn max_touches() -> i32 {
    6
}
fn touch_multiplier() -> f32 {
    1.1
}
fn max_hit_force() -> f32 {
    1500.0
}
fn hit_force_scale() -> f32 {
    0.5
}
fn height_scale() -> f32 {
    0.3
}
fn vel_goal_scale() -> f32 {
    0.2
}
fn max_travel_dist() -> f32 {
    2000.0
}
fn travel_scale() -> f32 {
    0.4
}
fn closing_scale() -> f32 {
    0.05
}
fn air_roll_scale() -> f32 {
    0.08
}
fn air_roll_min_input() -> f32 {
    0.3
}
fn near_distance() -> f32 {
    400.0
}

/// While the ball is above 123 uu and the car is in the air (or its wheels are on the ball): each fresh
/// touch pays up to 0.4 for how far the ball went since the last one, and (for the first `max_touches`) up
/// to 1 for hit strength, ball height and aim at the net, times 1.1 per earlier touch. On other steps, up
/// to 0.05 for flying at the ball, and up to 0.08 for air rolling while flying toward the net: both
/// anywhere, even far from the ball. 0 and a fresh start when either comes down.
#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HumanAirDribble {
    /// Touches that pay the touch reward in one play (later ones pay only the distance part).
    #[serde(default = "max_touches")]
    pub max_touches: i32,
    /// Each paid touch is worth this many times the one before it.
    #[serde(default = "touch_multiplier")]
    pub touch_multiplier: f32,
    /// The change of the ball's velocity (uu/s, over the step) that counts as the hardest hit.
    #[serde(default = "max_hit_force")]
    pub max_hit_force: f32,
    /// What the hardest hit adds to a touch.
    #[serde(default = "hit_force_scale")]
    pub hit_force_scale: f32,
    /// What a touch at the ceiling's height adds (less lower down).
    #[serde(default = "height_scale")]
    pub height_scale: f32,
    /// What a touch adds when the ball then flies straight at the opponents' net.
    #[serde(default = "vel_goal_scale")]
    pub vel_goal_scale: f32,
    /// How far (uu) the ball must have gone since the last touch for the most distance pay.
    #[serde(default = "max_travel_dist")]
    pub max_travel_dist: f32,
    /// The most distance pay a touch adds.
    #[serde(default = "travel_scale")]
    pub travel_scale: f32,
    /// The most a step without a touch pays for flying at the ball (at the car's top speed).
    #[serde(default = "closing_scale")]
    pub closing_scale: f32,
    /// The most a step pays for air rolling while flying toward the opponents' net (at top speed).
    #[serde(default = "air_roll_scale")]
    pub air_roll_scale: f32,
    /// How far (0 to 1) the roll input must be held to count as air rolling.
    #[serde(default = "air_roll_min_input")]
    pub air_roll_min_input: f32,
    /// true: the distance pay counts only how much closer to the opponents' goal the ball got since the last
    /// touch (as air_dribble's aim_at_goal); false: any distance, in any direction (the source).
    #[serde(default)]
    pub aim_at_goal: bool,
}

impl Reward for HumanAirDribble {
    fn every_step(&self) -> bool {
        true
    }

    /// Touches paid, touching now, the ball where it was last touched, and its velocity a step ago.
    fn memory(&self) -> usize {
        MEMORY
    }

    fn value_remembering(
        &self,
        _prev: &GameSnapshot,
        cur: &GameSnapshot,
        events: &StepEvents,
        car: usize,
        memory: &mut [f32],
    ) -> f32 {
        pay(self, None, cur, events, car, memory)
    }
}

/// HumanAirDribble with the flying-at-the-ball and air-roll pay only after the play's first touch and while
/// the car is within `near_distance` of the ball, so neither can be earned away from it. Everything else as
/// HumanAirDribble.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HumanAirDribbleFixed {
    /// Touches that pay the touch reward in one play (later ones pay only the distance part).
    #[serde(default = "max_touches")]
    pub max_touches: i32,
    /// Each paid touch is worth this many times the one before it.
    #[serde(default = "touch_multiplier")]
    pub touch_multiplier: f32,
    /// The change of the ball's velocity (uu/s, over the step) that counts as the hardest hit.
    #[serde(default = "max_hit_force")]
    pub max_hit_force: f32,
    /// What the hardest hit adds to a touch.
    #[serde(default = "hit_force_scale")]
    pub hit_force_scale: f32,
    /// What a touch at the ceiling's height adds (less lower down).
    #[serde(default = "height_scale")]
    pub height_scale: f32,
    /// What a touch adds when the ball then flies straight at the opponents' net.
    #[serde(default = "vel_goal_scale")]
    pub vel_goal_scale: f32,
    /// How far (uu) the ball must have gone since the last touch for the most distance pay.
    #[serde(default = "max_travel_dist")]
    pub max_travel_dist: f32,
    /// The most distance pay a touch adds.
    #[serde(default = "travel_scale")]
    pub travel_scale: f32,
    /// The most a step without a touch pays for flying at the ball (at the car's top speed).
    #[serde(default = "closing_scale")]
    pub closing_scale: f32,
    /// The most a step pays for air rolling while flying toward the opponents' net (at top speed).
    #[serde(default = "air_roll_scale")]
    pub air_roll_scale: f32,
    /// How far (0 to 1) the roll input must be held to count as air rolling.
    #[serde(default = "air_roll_min_input")]
    pub air_roll_min_input: f32,
    /// How close (uu, car to ball centre) the car must be for the flying-at-the-ball and air-roll pay.
    #[serde(default = "near_distance")]
    pub near_distance: f32,
    /// true: the distance pay counts only how much closer to the opponents' goal the ball got since the last
    /// touch (as air_dribble's aim_at_goal); false: any distance, in any direction.
    #[serde(default = "aim_on")]
    pub aim_at_goal: bool,
}

fn aim_on() -> bool {
    true
}

impl HumanAirDribbleFixed {
    fn base(&self) -> HumanAirDribble {
        HumanAirDribble {
            max_touches: self.max_touches,
            touch_multiplier: self.touch_multiplier,
            max_hit_force: self.max_hit_force,
            hit_force_scale: self.hit_force_scale,
            height_scale: self.height_scale,
            vel_goal_scale: self.vel_goal_scale,
            max_travel_dist: self.max_travel_dist,
            travel_scale: self.travel_scale,
            closing_scale: self.closing_scale,
            air_roll_scale: self.air_roll_scale,
            air_roll_min_input: self.air_roll_min_input,
            aim_at_goal: self.aim_at_goal,
        }
    }
}

impl Reward for HumanAirDribbleFixed {
    fn every_step(&self) -> bool {
        true
    }

    /// Touches paid, touching now, the ball where it was last touched, and its velocity a step ago.
    fn memory(&self) -> usize {
        MEMORY
    }

    fn value_remembering(
        &self,
        _prev: &GameSnapshot,
        cur: &GameSnapshot,
        events: &StepEvents,
        car: usize,
        memory: &mut [f32],
    ) -> f32 {
        pay(
            &self.base(),
            Some(self.near_distance),
            cur,
            events,
            car,
            memory,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet, touched};

    fn defaults() -> HumanAirDribble {
        serde_json::from_value(serde_json::json!({})).unwrap()
    }

    fn fixed() -> HumanAirDribbleFixed {
        serde_json::from_value(serde_json::json!({})).unwrap()
    }

    /// Blue's car (0) in the air under a high ball, Orange's (1) far away on the floor.
    fn air_game() -> GameSnapshot {
        let mut g = game(
            Vec3A::new(0.0, 0.0, 1022.0),
            &[
                (Team::Blue, Vec3A::new(0.0, -150.0, 900.0)),
                (Team::Orange, Vec3A::new(0.0, 4000.0, 17.0)),
            ],
        );
        g.cars[0].on_ground = false;
        g
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    /// With aim_at_goal the distance part pays only the ball's progress toward the goal.
    #[test]
    fn aim_at_goal_pays_the_distance_part_only_for_getting_closer_to_the_goal() {
        let travel = |aim: bool, to: Vec3A| {
            let r = HumanAirDribble {
                aim_at_goal: aim,
                max_touches: 0, // only the distance part
                ..defaults()
            };
            let mut memory = [0.0; MEMORY];
            let mut g = air_game();
            r.value_remembering(&g, &g, &touched(quiet(2), 0), 0, &mut memory);
            g.ball.pos = to;
            g.cars[0].body.pos = to - Vec3A::new(0.0, 150.0, 120.0);
            let mut second = touched(quiet(2), 0);
            second.cars[0].touched_ball = true;
            memory[IN_TOUCH] = 0.0;
            r.value_remembering(&g, &g, &second, 0, &mut memory)
        };
        let toward = Vec3A::new(0.0, 1000.0, 1022.0);
        let sideways = Vec3A::new(1000.0, 0.0, 1022.0);
        let back = Vec3A::new(0.0, -1000.0, 1022.0);
        assert!(
            close(travel(false, sideways), 0.4 * 0.5),
            "source: any direction"
        );
        assert!(close(travel(true, toward), 0.4 * 0.5));
        assert!(travel(true, sideways) < 0.01, "sideways barely closer");
        assert_eq!(travel(true, back), 0.0);
        assert!(fixed().aim_at_goal && !defaults().aim_at_goal);
    }

    #[test]
    fn a_fresh_touch_pays_strength_height_and_aim_and_later_ones_more_and_the_distance() {
        let r = defaults();
        let mut memory = [0.0; MEMORY];
        let mut g = air_game();
        g.ball.vel = Vec3A::new(0.0, 0.0, -100.0);
        assert_eq!(r.value_remembering(&g, &g, &quiet(2), 0, &mut memory), 0.0);
        // A hit straight at the net back (y 6000), changing the ball's velocity by 750 uu/s.
        g.ball.vel = Vec3A::new(0.0, 650.0, 0.0);
        g.ball.vel = (attack_net_back(Team::Blue) - g.ball.pos).normalize() * g.ball.vel.length();
        let change = g.ball.vel.distance(Vec3A::new(0.0, 0.0, -100.0));
        let base = 0.5 * (change / 1500.0) + 0.3 * (1022.0 / CEILING_Z) + 0.2;
        let first = r.value_remembering(&g, &g, &touched(quiet(2), 0), 0, &mut memory);
        assert!(close(first, base), "{first} vs {base}");
        // Touching again on the next step is the same touch: no touch pay (and no closing pay).
        assert_eq!(
            r.value_remembering(&g, &g, &touched(quiet(2), 0), 0, &mut memory),
            0.0
        );
        // A step apart, then a second fresh touch 1000 uu further: distance pay plus 1.1 times the touch pay.
        r.value_remembering(&g, &g, &quiet(2), 0, &mut memory);
        g.ball.pos.y += 1000.0;
        g.cars[0].body.pos.y += 1000.0;
        let second = r.value_remembering(&g, &g, &touched(quiet(2), 0), 0, &mut memory);
        let height_aim = 0.3 * (1022.0 / CEILING_Z) + 0.2 * aim_of(&g);
        assert!(close(second, 0.4 * 0.5 + 1.1 * height_aim), "{second}");
    }

    fn aim_of(g: &GameSnapshot) -> f32 {
        let speed = g.ball.vel.length();
        (g.ball.vel / speed)
            .dot((attack_net_back(Team::Blue) - g.ball.pos).normalize())
            .clamp(0.0, 1.0)
    }

    #[test]
    fn after_max_touches_only_the_distance_pays_and_coming_down_starts_over() {
        let r: HumanAirDribble =
            serde_json::from_value(serde_json::json!({"max_touches": 1})).unwrap();
        let mut memory = [0.0; MEMORY];
        let mut g = air_game();
        assert!(r.value_remembering(&g, &g, &touched(quiet(2), 0), 0, &mut memory) > 0.0);
        r.value_remembering(&g, &g, &quiet(2), 0, &mut memory);
        g.ball.pos.y += 2000.0;
        g.cars[0].body.pos.y += 2000.0;
        let later = r.value_remembering(&g, &g, &touched(quiet(2), 0), 0, &mut memory);
        assert!(close(later, 0.4), "only the distance part: {later}");
        g.cars[0].on_ground = true;
        g.cars[0].body.pos.z = 17.0;
        assert_eq!(
            r.value_remembering(&g, &g, &quiet(2), 0, &mut memory),
            0.0,
            "landed"
        );
        assert_eq!(memory, [0.0; MEMORY], "a fresh start");
        let mut low = air_game();
        low.ball.pos.z = 100.0;
        assert_eq!(
            r.value_remembering(&low, &low, &touched(quiet(2), 0), 0, &mut memory),
            0.0,
            "ball too low"
        );
    }

    #[test]
    fn wheels_on_the_ball_count_as_in_the_air() {
        let r = defaults();
        let mut memory = [0.0; MEMORY];
        let mut g = air_game();
        // Upside down under the ball, wheels on it (a flip reset's contact): on_ground, the ball on the
        // wheels' side.
        g.cars[0].on_ground = true;
        g.cars[0].body.pos = Vec3A::new(0.0, 0.0, 900.0);
        g.cars[0].body.rot = Mat3A::from_rotation_x(std::f32::consts::PI);
        assert!(r.value_remembering(&g, &g, &touched(quiet(2), 0), 0, &mut memory) > 0.0);
    }

    #[test]
    fn the_original_pays_closing_and_air_roll_anywhere_and_the_fixed_one_only_near_after_a_touch() {
        let (r, f) = (defaults(), fixed());
        // Far from the ball (3000 uu), flying at it and toward the net, rolling.
        let mut g = air_game();
        g.cars[0].body.pos = Vec3A::new(0.0, -3000.0, 1000.0);
        g.cars[0].body.vel = Vec3A::new(0.0, 2300.0, 0.0);
        let mut events = quiet(2);
        events.details[0].controls.roll = 1.0;
        let (mut m1, mut m2) = ([0.0; MEMORY], [0.0; MEMORY]);
        let original = r.value_remembering(&g, &g, &events, 0, &mut m1);
        let toward_ball = (g.ball.pos - g.cars[0].body.pos).normalize().y;
        let toward_net = (attack_net_back(Team::Blue) - g.cars[0].body.pos)
            .normalize()
            .y;
        assert!(
            close(original, 0.05 * toward_ball + 0.08 * toward_net),
            "{original}"
        );
        assert_eq!(
            f.value_remembering(&g, &g, &events, 0, &mut m2),
            0.0,
            "far, no touch"
        );
        // Near the ball but before any touch: still nothing for the fixed one.
        g.cars[0].body.pos = Vec3A::new(0.0, -300.0, 1000.0);
        assert_eq!(
            f.value_remembering(&g, &g, &events, 0, &mut m2),
            0.0,
            "no touch yet"
        );
        // After a touch, near: paid as the original.
        f.value_remembering(&g, &g, &touched(quiet(2), 0), 0, &mut m2);
        let near = f.value_remembering(&g, &g, &events, 0, &mut m2);
        let mut m3 = [0.0; MEMORY];
        r.value_remembering(&g, &g, &touched(quiet(2), 0), 0, &mut m3);
        assert!(near > 0.0 && close(near, r.value_remembering(&g, &g, &events, 0, &mut m3)));
        // After a touch but now far: nothing again.
        g.cars[0].body.pos = Vec3A::new(0.0, -1500.0, 1000.0);
        assert_eq!(
            f.value_remembering(&g, &g, &events, 0, &mut m2),
            0.0,
            "far again"
        );
    }

    #[test]
    fn orange_is_paid_as_blue_toward_its_own_attacking_net() {
        let r = defaults();
        let mut blue = air_game();
        blue.ball.vel = (attack_net_back(Team::Blue) - blue.ball.pos).normalize() * 800.0;
        // The same play turned half a turn, made by Orange's car (1).
        let mut orange = blue.clone();
        orange.ball.pos = as_blue(Team::Orange, orange.ball.pos);
        orange.ball.vel = as_blue(Team::Orange, orange.ball.vel);
        orange.cars.swap(0, 1);
        orange.cars[1].team = Team::Orange;
        orange.cars[1].body.pos = as_blue(Team::Orange, orange.cars[1].body.pos);
        orange.cars[0].team = Team::Blue;
        let (mut m1, mut m2) = ([0.0; MEMORY], [0.0; MEMORY]);
        let b = r.value_remembering(&blue, &blue, &touched(quiet(2), 0), 0, &mut m1);
        let o = r.value_remembering(&orange, &orange, &touched(quiet(2), 1), 1, &mut m2);
        assert!(b > 0.0 && close(b, o), "{b} vs {o}");
        // Someone else's touch is not this car's.
        let mut m5 = [0.0; MEMORY];
        let mut other = touched(quiet(2), 0);
        other.last_touch = Some(1);
        assert_eq!(r.value_remembering(&blue, &blue, &other, 0, &mut m5), 0.0);
    }
}
