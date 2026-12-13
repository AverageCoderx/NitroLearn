//! Air dribbles at the opponents' net (AirdribbleRewardV1, V3). V1Airroll: a V1 whose touches pay only while
//! air rolling; V3 adds the ball's turn on a touch.
//! From community GigaLearn bots' rewards (their CommonRewards.h), whose author let them be used (CREDITS.md).
//! Changed: the last heights, shared by all cars, are each car's own; boost 0.30/0.15 (written for 0-1) is
//! 30/15 of 100; the Blue-only field checks are read in each team's own view (the air roll too).

use crate::custom::prelude::*;

/// The source's ball radius (92.75).
const RADIUS: f32 = 92.75;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    V1,
    V1Airroll,
    V3,
}

struct Shape {
    kind: Kind,
    air_roll_weight: f32,
    touch_weight: f32,
}

/// The three rewards' shared maths. `memory`: this car's height and the ball's on the step before.
fn airdribble(
    shape: &Shape,
    prev: &GameSnapshot,
    cur: &GameSnapshot,
    events: &StepEvents,
    car: usize,
    memory: &mut [f32],
) -> f32 {
    let me = &cur.cars[car];
    // Everything in Blue's view (attacking +y), as the source's field checks were written.
    let ball = as_blue(me.team, cur.ball.pos);
    let pos = as_blue(me.team, me.body.pos);
    let roll = as_blue(me.team, me.body.ang_vel).y;
    let touched = events.cars[car].touched_ball;
    let dist = ball.distance(pos);
    let facing = as_blue(me.team, me.body.forward()).dot((ball - pos).normalize_or_zero());
    let largest_x = (6000.0 - ball.y.max(0.0)) * 0.683;
    let air_roll = roll / 5.5 * shape.air_roll_weight;
    let pure_air_roll = if roll > 2.0 { roll / 5.5 } else { 0.0 };
    let offensive = cosine(
        cur.ball.pos - me.body.pos,
        attack_net_back(me.team) - me.body.pos,
    );
    let airroll_kind = shape.kind != Kind::V1;
    let boost = me.boost;

    let mut reward = 0.0;
    let gate = !me.on_ground
        && ball.z > 250.0
        && pos.z < ball.z
        && ball.y > 1000.0
        && ball.x.abs() + RADIUS < largest_x;
    if gate {
        let ascending = pos.z > memory[0] && ball.z > memory[1];
        // V1 climbs either way; V1Airroll and V3 only with some boost left.
        let climbing = ascending && (!airroll_kind || boost > 0.0);
        let behind = pos.y < ball.y;
        let near = dist < 400.0 && facing > 0.74;
        let touch = if airroll_kind {
            shape.touch_weight * pure_air_roll
        } else {
            shape.touch_weight
        };
        let full_boost = if climbing { 30.0 } else { 15.0 };
        if near && boost > full_boost {
            if behind {
                if touched {
                    reward += touch;
                }
                reward += 5.0;
                if !(airroll_kind && climbing) {
                    reward += air_roll * 2.5;
                }
            }
            reward += facing;
            reward += (1.0 - dist / 400.0) * 7.5;
        } else if near && (!airroll_kind || boost > 0.0) {
            if behind {
                if touched {
                    reward += touch / 2.0;
                }
                reward += 2.5;
                if !airroll_kind && boost > 0.0 {
                    reward += air_roll * 1.25;
                }
            }
            reward += facing / 2.0;
            reward += (1.0 - dist / 400.0) * (7.5 / 2.0);
        }
        if !climbing {
            reward /= 2.0;
        }
    }

    if shape.kind == Kind::V3 && touched {
        // The ball's turn on the touch, against its velocity on the step before.
        let (before, after) = (prev.ball.vel, cur.ball.vel);
        let (slow, fast) = (before.length(), after.length());
        if slow > 300.0 && fast > 300.0 {
            let cos = (before / slow).dot(after / fast).clamp(-1.0, 1.0);
            reward += (1.0 - cos) * pure_air_roll * shape.touch_weight;
        }
    }

    memory[0] = pos.z;
    memory[1] = ball.z;

    let height = if ball.z > 2000.0 {
        2000.0
    } else if ball.z < GOAL_HEIGHT - RADIUS * 3.5 {
        0.0
    } else {
        ball.z
    };
    reward *= offensive;
    if !me.on_ground && dist < 400.0 && facing > 0.7 {
        reward += height / 50.0;
    }
    reward / 100.0
}

/// Every step of an air dribble toward the net (car under the ball, ball high in the attacking half, within
/// the cone in front of the net): up to about 0.1 for being close, facing it and behind it with boost, plus
/// `touch_weight`/100 on a touch, times how well the ball lines up with the net; plus ball height/5000 when
/// close in the air. Can go below 0 (ball away from the net, or a negative air roll).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AirdribbleV1 {
    /// Weight of the air roll term (the car's spin about the field's long axis) (the sources use 5 or 75).
    #[serde(default = "five")]
    pub air_roll_weight: f32,
    /// What a touch adds before the /100 (half that with little boost) (the sources use 40 or 25).
    #[serde(default = "forty")]
    pub touch_weight: f32,
}

fn five() -> f32 {
    5.0
}

fn forty() -> f32 {
    40.0
}

fn fifty() -> f32 {
    50.0
}

fn ten() -> f32 {
    10.0
}

impl Reward for AirdribbleV1 {
    fn every_step(&self) -> bool {
        true
    }

    /// This car's height and the ball's on the step before.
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
        let shape = Shape {
            kind: Kind::V1,
            air_roll_weight: self.air_roll_weight,
            touch_weight: self.touch_weight,
        };
        airdribble(&shape, prev, cur, events, car, memory)
    }
}

/// AirdribbleV1 as one source had it: a touch pays only while the car air rolls one way faster than
/// 2 rad/s (`touch_weight` × the roll speed / 5.5), climbing needs boost, and the air roll term counts only
/// when not climbing. Same range as AirdribbleV1.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AirdribbleV1Airroll {
    /// Weight of the air roll term (the source: 50; 5 was its default).
    #[serde(default = "fifty")]
    pub air_roll_weight: f32,
    /// A touch while air rolling pays this × the roll speed / 5.5 before the /100 (the source: 10).
    #[serde(default = "ten")]
    pub touch_weight: f32,
}

impl Reward for AirdribbleV1Airroll {
    fn every_step(&self) -> bool {
        true
    }

    /// This car's height and the ball's on the step before.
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
        let shape = Shape {
            kind: Kind::V1Airroll,
            air_roll_weight: self.air_roll_weight,
            touch_weight: self.touch_weight,
        };
        airdribble(&shape, prev, cur, events, car, memory)
    }
}

/// AirdribbleV1Airroll plus, on a touch while air rolling, the ball's change of direction (0 straight on to
/// 2 reversed) × the roll speed / 5.5 × `touch_weight` / 100, when the ball was and is faster than 300 uu/s.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AirdribbleV3 {
    /// Weight of the air roll term (the source: 50).
    #[serde(default = "fifty")]
    pub air_roll_weight: f32,
    /// Weight of a touch while air rolling and of the ball's turn (the source: 10).
    #[serde(default = "ten")]
    pub touch_weight: f32,
}

impl Reward for AirdribbleV3 {
    fn every_step(&self) -> bool {
        true
    }

    /// This car's height and the ball's on the step before.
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
        let shape = Shape {
            kind: Kind::V3,
            air_roll_weight: self.air_roll_weight,
            touch_weight: self.touch_weight,
        };
        airdribble(&shape, prev, cur, events, car, memory)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet, touched};

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    /// Turned to face `forward`, wheels down.
    fn facing(forward: Vec3A) -> Mat3A {
        let x = forward.normalize();
        let y = Vec3A::Z.cross(x).normalize();
        Mat3A::from_cols(x, y, x.cross(y))
    }

    /// Blue's car 300 uu behind and just below the ball, on the line from the car to the back of the
    /// opponents' net (so the ball lines up with it exactly), facing the ball, in the air with 33 boost;
    /// Orange's the same turned half a turn.
    fn scene(team: Team) -> GameSnapshot {
        let car = Vec3A::new(0.0, 2000.0, 300.0);
        let line = (Vec3A::new(0.0, 6000.0, GOAL_HEIGHT / 2.0) - car).normalize();
        let mut g = game(car + line * 300.0, &[(Team::Blue, car)]);
        g.cars[0].on_ground = false;
        g.cars[0].body.rot = facing(line);
        if team == Team::Orange {
            g.ball.pos = as_blue(Team::Orange, g.ball.pos);
            let body = &mut g.cars[0].body;
            body.pos = as_blue(Team::Orange, body.pos);
            body.rot = facing(as_blue(Team::Orange, line));
            g.cars[0].team = Team::Orange;
        }
        g
    }

    fn rolling(mut g: GameSnapshot, roll: f32) -> GameSnapshot {
        let sign = if g.cars[0].team == Team::Blue {
            1.0
        } else {
            -1.0
        };
        g.cars[0].body.ang_vel = Vec3A::new(0.0, roll * sign, 0.0);
        g
    }

    /// Close (300 uu), facing, behind, with boost, climbing: 5 + 1 + (1 − 300/400) × 7.5.
    const FULL: f32 = 7.875;

    #[test]
    fn v1_pays_a_climbing_air_dribble_and_its_touches_for_either_team() {
        let r: AirdribbleV1 = serde_json::from_value(serde_json::json!({})).unwrap();
        assert!(r.air_roll_weight == 5.0 && r.touch_weight == 40.0);
        for team in [Team::Blue, Team::Orange] {
            let g = scene(team);
            let paid = r.value_remembering(&g, &g, &quiet(1), 0, &mut [0.0, 0.0]);
            assert!(close(paid, FULL / 100.0), "{team:?}: {paid}");
            let hit = r.value_remembering(&g, &g, &touched(quiet(1), 0), 0, &mut [0.0, 0.0]);
            assert!(close(hit, (FULL + 40.0) / 100.0));
            let spin = rolling(g.clone(), 3.0);
            let rolled = r.value_remembering(&spin, &spin, &quiet(1), 0, &mut [0.0, 0.0]);
            assert!(close(rolled, (FULL + 3.0 / 5.5 * 5.0 * 2.5) / 100.0));
        }
    }

    #[test]
    fn v1_halves_when_not_climbing_and_needs_30_boost_for_the_full_amount() {
        let r = AirdribbleV1 {
            air_roll_weight: 5.0,
            touch_weight: 40.0,
        };
        let g = scene(Team::Blue);
        let mut memory = [0.0, 0.0];
        assert!(close(
            r.value_remembering(&g, &g, &quiet(1), 0, &mut memory),
            FULL / 100.0
        ));
        assert_eq!(memory, [g.cars[0].body.pos.z, g.ball.pos.z]);
        // The same heights again: not climbing, so half.
        assert!(close(
            r.value_remembering(&g, &g, &quiet(1), 0, &mut memory),
            FULL / 200.0
        ));
        // A fresh episode's memory climbs again.
        assert!(close(
            r.value_remembering(&g, &g, &quiet(1), 0, &mut [0.0, 0.0]),
            FULL / 100.0
        ));
        // 20 boost of 100 is under the 30 needed: the half amount (the source's 0.30 let any boost through).
        let mut low = g.clone();
        low.cars[0].boost = 20.0;
        let half = 2.5 + 0.5 + (1.0 - 300.0 / 400.0) * 3.75;
        assert!(close(
            r.value_remembering(&low, &low, &quiet(1), 0, &mut [0.0, 0.0]),
            half / 100.0
        ));
    }

    #[test]
    fn each_car_remembers_its_own_heights() {
        let r = AirdribbleV1 {
            air_roll_weight: 5.0,
            touch_weight: 40.0,
        };
        let mut g = scene(Team::Blue);
        let mate = g.cars[0];
        g.cars.push(mate);
        let mut memory = [0.0; 4];
        let (first, second) = memory.split_at_mut(2);
        let a = r.value_remembering(&g, &g, &quiet(2), 0, first);
        let b = r.value_remembering(&g, &g, &quiet(2), 1, second);
        assert!(close(a, b), "the second car climbs too: {a} {b}");
    }

    #[test]
    fn nothing_outside_the_air_dribble() {
        let r = AirdribbleV1 {
            air_roll_weight: 5.0,
            touch_weight: 40.0,
        };
        let mut ground = scene(Team::Blue);
        ground.cars[0].on_ground = true;
        assert_eq!(
            r.value_remembering(&ground, &ground, &quiet(1), 0, &mut [0.0, 0.0]),
            0.0
        );
        // Blue's scene in Orange's own half (the source paid Orange here, for Blue's half only).
        let mut own_half = scene(Team::Blue);
        own_half.cars[0].team = Team::Orange;
        assert!(r.value_remembering(&own_half, &own_half, &quiet(1), 0, &mut [0.0, 0.0]) <= 0.0);
    }

    #[test]
    fn v1_airroll_pays_touches_only_while_rolling() {
        let r: AirdribbleV1Airroll = serde_json::from_value(serde_json::json!({})).unwrap();
        assert!(r.air_roll_weight == 50.0 && r.touch_weight == 10.0);
        let g = scene(Team::Orange);
        let hit = r.value_remembering(&g, &g, &touched(quiet(1), 0), 0, &mut [0.0, 0.0]);
        assert!(close(hit, FULL / 100.0), "no roll, no touch pay");
        let spin = rolling(g.clone(), 3.0);
        let rolled = r.value_remembering(&spin, &spin, &touched(quiet(1), 0), 0, &mut [0.0, 0.0]);
        assert!(close(rolled, (FULL + 10.0 * 3.0 / 5.5) / 100.0), "{rolled}");
        // Climbing without boost: the not-climbing branches, which need boost too.
        let mut empty = g.clone();
        empty.cars[0].boost = 0.0;
        assert_eq!(
            r.value_remembering(&empty, &empty, &quiet(1), 0, &mut [0.0, 0.0]),
            0.0
        );
    }

    #[test]
    fn v3_adds_the_balls_turn_on_a_rolling_touch() {
        let r: AirdribbleV3 = serde_json::from_value(serde_json::json!({})).unwrap();
        let mut prev = rolling(scene(Team::Blue), 3.0);
        prev.ball.vel = Vec3A::new(0.0, 1000.0, 0.0);
        let mut cur = prev.clone();
        cur.ball.vel = Vec3A::new(1000.0, 0.0, 0.0);
        let pure = 3.0 / 5.5;
        let paid = r.value_remembering(&prev, &cur, &touched(quiet(1), 0), 0, &mut [0.0, 0.0]);
        assert!(
            close(paid, (FULL + 10.0 * pure + 10.0 * pure) / 100.0),
            "{paid}"
        );
        let v1 = AirdribbleV1Airroll {
            air_roll_weight: 50.0,
            touch_weight: 10.0,
        };
        let plain = v1.value_remembering(&prev, &cur, &touched(quiet(1), 0), 0, &mut [0.0, 0.0]);
        assert!(close(plain, (FULL + 10.0 * pure) / 100.0));
        let untouched = r.value_remembering(&prev, &cur, &quiet(1), 0, &mut [0.0, 0.0]);
        assert!(close(untouched, FULL / 100.0));
    }

    #[test]
    fn listed_as_every_step_with_their_settings() {
        for name in ["airdribble_v1", "airdribble_v1_airroll", "airdribble_v3"] {
            let info = crate::custom::REWARDS
                .iter()
                .find(|i| i.name == name)
                .unwrap();
            assert!(info.every_step && info.params.len() == 2, "{name}");
        }
    }
}
