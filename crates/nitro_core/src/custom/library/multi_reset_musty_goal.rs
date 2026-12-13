//! Double and triple reset musty goals: an aerial play with two (or three) flip resets off the ball where
//! neither the car nor the ball touched the ground, then a musty, paid only on the goal. One aerial play: from
//! the step the car leaves the arena (floor, wall or ceiling) until its team scores. In it the car gets two (or
//! three) flip resets off the ball, then musties the ball off the latest one (a back flip with the ball over its
//! roof, touched within 0.4 s), and the goal follows within goal_window. The play is void when the car touches
//! the arena before the musty, the ball touches the field's floor at any point from the take-off to the goal, or
//! another car touches the ball after the musty. Resets and mustys are found as mechanics.rs counts them
//! (`flip_reset_over_steps`, its musty rule), so the play stats and this reward agree.
//! group: moves

use crate::custom::prelude::*;

use crate::custom::library::aerial_kit::*;

/// A flip reset: the ball's centre this close to the car's (uu), as mechanics.rs and flip_reset's default.
const RESET_BALL_DIST: f32 = 350.0;
/// A musty: at the back flip's start the ball sits this far over the roof (uu, along the car's up) with its centre
/// at most MUSTY_BALL_DIST from the car's, and the car touches it within MUSTY_TOUCH_SECONDS (mechanics.rs).
const MUSTY_ROOF_MIN: f32 = 40.0;
const MUSTY_BALL_DIST: f32 = 320.0;
const MUSTY_TOUCH_SECONDS: f32 = 0.4;

/// No musty yet in the play.
const NONE: i32 = 0;
/// The car started a back flip off a reset with the ball over the roof, its touch not yet seen.
const DODGED: i32 = 1;
/// The musty touched the ball.
const DONE: i32 = 2;

kept! {
    /// The aerial play's state between steps.
    struct Play {
        /// A play is going on: the car left the arena and nothing has voided it.
        active: bool,
        /// flip_reset_over_steps's state: in the air with no flip left, waiting for a reset.
        reset_waiting: bool,
        /// Flip resets in the play so far.
        resets: i32,
        /// NONE, DODGED or DONE.
        musty: i32,
        /// The tick the back flip started (DODGED) and the musty's last touch (DONE).
        musty_tick: f32,
        /// The resets the musty came off.
        musty_resets: i32,
    }
}

/// A goal off a double or triple reset musty, as above: double_pay for two resets before the musty, triple_pay for
/// three or more (times 1 + goal_speed_bonus x the goal's speed share, when that is on). Paid only on the goal.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultiResetMustyGoal {
    /// The fewest flip resets before the musty (2: a double reset musty; 3: triples only).
    #[serde(default = "min_resets")]
    pub min_resets: i32,
    /// The pay for a goal off a musty after exactly two resets.
    #[serde(default = "double_pay")]
    pub double_pay: f32,
    /// The pay for a goal off a musty after three resets or more.
    #[serde(default = "triple_pay")]
    pub triple_pay: f32,
    /// The goal must come within this long (s) of the musty's touch.
    #[serde(default = "goal_window")]
    pub goal_window: f32,
    /// The car must stay off the arena until the goal too (false: only until the musty, so it may land while the
    /// ball flies in; the ball must stay off the floor until the goal either way).
    #[serde(default = "car_air_until_goal")]
    pub car_air_until_goal: bool,
    /// The pay also times (1 + this x the ball's speed into the net, 0 at goal_speed_zero to 1 at goal_speed_full)
    /// (0: off).
    #[serde(default = "goal_speed_bonus")]
    pub goal_speed_bonus: f32,
    /// ...the speed (uu/s) with no bonus...
    #[serde(default = "goal_speed_zero")]
    pub goal_speed_zero: f32,
    /// ...and with all of it.
    #[serde(default = "goal_speed_full")]
    pub goal_speed_full: f32,
}

defaults! { MultiResetMustyGoal {
    min_resets: i32 = 2,
    double_pay: f32 = 1.0,
    triple_pay: f32 = 2.0,
    goal_window: f32 = 3.0,
    car_air_until_goal: bool = false,
    goal_speed_bonus: f32 = 0.0,
    goal_speed_zero: f32 = 2778.0,
    goal_speed_full: f32 = 4167.0,
} }

impl MultiResetMustyGoal {
    /// One step of the play for `car` (after the goal, if any, has been judged on the state before it).
    fn follow(
        &self,
        play: &mut Play,
        prev: &GameSnapshot,
        cur: &GameSnapshot,
        events: &StepEvents,
        car: usize,
        now: f32,
    ) {
        let (pp, p) = (&prev.cars[car], &cur.cars[car]);
        let airborne = !on_arena_surface(p) && !p.is_demoed;
        if !play.active {
            if airborne && (on_arena_surface(pp) || pp.is_demoed) {
                // The take-off: a new play
                *play = Play {
                    active: true,
                    ..Play::default()
                };
            } else {
                return;
            }
        }
        // Void: the car back on the arena before the musty (or before the goal, with car_air_until_goal), the ball
        // on the field's floor, or another car on the ball after the musty
        let others = events
            .cars
            .iter()
            .enumerate()
            .any(|(c, e)| c != car && e.touched_ball);
        if (!airborne && (play.musty != DONE || self.car_air_until_goal))
            || events.ball_on_field_floor
            || (play.musty == DONE && others)
        {
            *play = Play::default();
            return;
        }
        let reset;
        (reset, play.reset_waiting) =
            flip_reset_over_steps(play.reset_waiting, pp, p, cur.ball.pos, RESET_BALL_DIST);
        if reset {
            play.resets += 1;
            if play.musty == DONE {
                // A reset after the musty: the musty's ball is gone, a new one may come
                play.musty = NONE;
            }
        }
        let seconds = |tick: f32| (now - tick) / 120.0;
        let touched = events.cars[car].touched_ball;
        match play.musty {
            DODGED if touched => {
                play.musty = DONE;
                play.musty_tick = now;
            }
            DODGED if seconds(play.musty_tick) > MUSTY_TOUCH_SECONDS => play.musty = NONE,
            // The musty's touches go on for a moment (the sling); a later touch is another touch, not the musty
            DONE if touched && seconds(play.musty_tick) > MUSTY_TOUCH_SECONDS => play.musty = NONE,
            DONE if touched => play.musty_tick = now,
            _ => {}
        }
        // A back flip off a reset with the ball over the roof (the state the step began with)
        let rel = prev.ball.pos - pp.body.pos;
        if p.has_flipped
            && !pp.has_flipped
            && events.detail(car).flip_rel_torque.y < -0.5
            && play.resets >= 1
            && rel.dot(pp.body.up()) >= MUSTY_ROOF_MIN
            && rel.length() <= MUSTY_BALL_DIST
        {
            play.musty = if touched { DONE } else { DODGED };
            play.musty_tick = now;
            play.musty_resets = play.resets;
        }
    }
}

impl Reward for MultiResetMustyGoal {
    fn memory(&self) -> usize {
        Clock::SIZE + Play::SIZE
    }

    fn value_remembering(
        &self,
        prev: &GameSnapshot,
        cur: &GameSnapshot,
        events: &StepEvents,
        car: usize,
        memory: &mut [f32],
    ) -> f32 {
        let (clock_mem, own) = memory.split_at_mut(Clock::SIZE);
        let mut clock = Clock::load(clock_mem);
        let first = clock.advance(events);
        clock.store(clock_mem);
        let mut play = if first {
            Play::default()
        } else {
            Play::load(own)
        };
        let team = cur.cars[car].team;
        let mut out = 0.0;
        if cur.goal_scored.is_some() && prev.goal_scored.is_none() {
            // Judged on the play as the step began, with this step's own voiding events
            let others = events
                .cars
                .iter()
                .enumerate()
                .any(|(c, e)| c != car && e.touched_ball);
            let landed = on_arena_surface(&cur.cars[car]) || cur.cars[car].is_demoed;
            if cur.goal_scored == Some(team)
                && play.active
                && play.musty == DONE
                && play.musty_resets >= self.min_resets
                && (clock.now - play.musty_tick) / 120.0 <= self.goal_window
                && !events.ball_on_field_floor
                && !others
                && !(self.car_air_until_goal && landed)
            {
                let pay = if play.musty_resets >= 3 {
                    self.triple_pay
                } else {
                    self.double_pay
                };
                let speed = clamp01(
                    (cur.ball.vel.length() - self.goal_speed_zero)
                        / (self.goal_speed_full - self.goal_speed_zero).max(1.0),
                );
                out = pay * (1.0 + self.goal_speed_bonus * speed);
            }
            play = Play::default();
        } else {
            self.follow(&mut play, prev, cur, events, car, clock.now);
        }
        play.store(own);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::*;

    /// The goals this tests aim at.
    fn net(team: Team) -> Vec3A {
        as_blue(team, Vec3A::new(0.0, 5300.0, 300.0))
    }

    /// A play scripted step by step: the car's state, the ball's place, the step's events.
    struct Script {
        team: Team,
        games: Vec<GameSnapshot>,
        events: Vec<StepEvents>,
    }

    impl Script {
        /// Car 0 of `team` on the floor of its own half, the ball above it; car 1 (the other team) far away.
        fn new(team: Team) -> Self {
            let other = if team == Team::Blue {
                Team::Orange
            } else {
                Team::Blue
            };
            let g = game(
                as_blue(team, Vec3A::new(0.0, -4000.0, 600.0)),
                &[
                    (team, as_blue(team, Vec3A::new(0.0, -4000.0, 17.0))),
                    (other, as_blue(team, Vec3A::new(3000.0, 4000.0, 17.0))),
                ],
            );
            Self {
                team,
                games: vec![g],
                events: Vec::new(),
            }
        }

        fn last(&self) -> GameSnapshot {
            self.games.last().unwrap().clone()
        }

        /// A step after which the car (and ball) moved up the field in the air; `edit` changes the new state.
        fn push(&mut self, edit: impl FnOnce(&mut GameSnapshot, &mut StepEvents)) {
            let mut g = self.last();
            let mut ev = quiet(2);
            g.goal_scored = None;
            let up = as_blue(self.team, Vec3A::new(0.0, 60.0, 0.0));
            g.cars[0].body.pos += up;
            g.ball.pos += up;
            edit(&mut g, &mut ev);
            self.games.push(g);
            self.events.push(ev);
        }

        /// Take off: the car leaves the floor (jump used, flip still held), ball above it.
        fn take_off(&mut self) {
            self.push(|g, _| {
                let c = &mut g.cars[0];
                c.on_ground = false;
                c.has_jumped = true;
                c.body.pos.z = 400.0;
                g.ball.pos.z = 700.0;
            });
        }

        /// No flip left (it was spent or ran out), car 200 under the ball.
        fn spend_flip(&mut self) {
            self.push(|g, _| {
                let c = &mut g.cars[0];
                c.has_flipped = true;
                c.can_flip = false;
                c.body.pos.z = 900.0;
                g.ball.pos.z = 1100.0;
            });
        }

        /// The wheels on the ball give the flip back (as RocketSim: on_ground with the wheels on the ball).
        fn reset(&mut self) {
            self.push(|g, ev| {
                let c = &mut g.cars[0];
                c.has_jumped = false;
                c.has_flipped = false;
                c.has_double_jumped = false;
                c.can_flip = true;
                c.on_ground = true;
                *ev = touched(quiet(2), 0);
            });
            // Off the ball again, holding the reset
            self.push(|g, _| g.cars[0].on_ground = false);
        }

        /// A back flip with the ball over the roof, touching it on the same step (`touch`) or not.
        fn musty(&mut self, touch: bool) {
            // The ball over the roof first (the car's up is +z, the ball 120 above it)
            self.push(|g, _| {
                let c = &mut g.cars[0];
                g.ball.pos = c.body.pos + Vec3A::new(0.0, 0.0, 120.0);
            });
            self.push(|g, ev| {
                let c = &mut g.cars[0];
                c.has_flipped = true;
                c.can_flip = false;
                ev.details[0].flip_rel_torque = Vec3A::new(0.0, -1.0, 0.0);
                if touch {
                    *ev = touched(ev.clone(), 0);
                }
            });
        }

        /// The ball flies into the net after `steps` steps (no touch); then the goal.
        fn goal(&mut self, steps: usize) {
            for _ in 0..steps {
                self.push(|_, _| {});
            }
            let team = self.team;
            self.push(|g, _| {
                g.ball.pos = net(team);
                g.ball.vel = as_blue(team, Vec3A::new(0.0, 3500.0, 0.0));
                g.goal_scored = Some(team);
            });
        }

        /// What the reward paid car 0 over the play (each step's pay).
        fn run(&self, r: &MultiResetMustyGoal) -> Vec<f32> {
            let mut memory = vec![0.0; r.memory()];
            (0..self.events.len())
                .map(|i| {
                    r.value_remembering(
                        &self.games[i],
                        &self.games[i + 1],
                        &self.events[i],
                        0,
                        &mut memory,
                    )
                })
                .collect()
        }
    }

    fn reward() -> MultiResetMustyGoal {
        serde_json::from_value(serde_json::json!({})).unwrap()
    }

    /// A play with `resets` resets then a musty and a goal; `edit` changes the script before the goal.
    fn play(team: Team, resets: usize, edit: impl FnOnce(&mut Script)) -> Script {
        let mut s = Script::new(team);
        s.take_off();
        for _ in 0..resets {
            s.spend_flip();
            s.reset();
        }
        s.musty(true);
        edit(&mut s);
        s.goal(6);
        s
    }

    fn total(s: &Script, r: &MultiResetMustyGoal) -> f32 {
        let pays = s.run(r);
        assert!(
            pays[..pays.len() - 1].iter().all(|&p| p == 0.0),
            "only the goal pays: {pays:?}"
        );
        *pays.last().unwrap()
    }

    #[test]
    fn listed() {
        assert_listed("multi_reset_musty_goal", 8);
    }

    #[test]
    fn a_double_reset_musty_goal_pays_double_pay_and_a_triple_triple_pay() {
        let r = reward();
        for team in [Team::Blue, Team::Orange] {
            assert_eq!(total(&play(team, 2, |_| {}), &r), 1.0, "double");
            assert_eq!(total(&play(team, 3, |_| {}), &r), 2.0, "triple");
            assert_eq!(
                total(&play(team, 4, |_| {}), &r),
                2.0,
                "four counts as a triple"
            );
        }
    }

    #[test]
    fn one_reset_or_none_pays_nothing_and_min_resets_three_wants_a_triple() {
        let r = reward();
        for team in [Team::Blue, Team::Orange] {
            assert_eq!(total(&play(team, 1, |_| {}), &r), 0.0);
            assert_eq!(total(&play(team, 0, |_| {}), &r), 0.0);
        }
        let triples = MultiResetMustyGoal {
            min_resets: 3,
            ..reward()
        };
        assert_eq!(total(&play(Team::Blue, 2, |_| {}), &triples), 0.0);
        assert_eq!(total(&play(Team::Blue, 3, |_| {}), &triples), 2.0);
    }

    #[test]
    fn the_ball_on_the_floor_anywhere_in_the_play_voids_it() {
        let r = reward();
        // Between the resets
        let mut s = Script::new(Team::Blue);
        s.take_off();
        s.spend_flip();
        s.reset();
        s.push(|_, ev| ev.ball_on_field_floor = true);
        s.spend_flip();
        s.reset();
        s.musty(true);
        s.goal(6);
        assert_eq!(total(&s, &r), 0.0, "before the musty");
        // Between the musty and the goal
        let s = play(Team::Blue, 2, |s| {
            s.push(|_, ev| ev.ball_on_field_floor = true)
        });
        assert_eq!(total(&s, &r), 0.0, "after the musty");
    }

    #[test]
    fn the_car_on_the_arena_before_the_musty_voids_it_and_after_it_only_with_car_air_until_goal() {
        let r = reward();
        let land = |s: &mut Script| {
            s.push(|g, _| {
                let c = &mut g.cars[0];
                c.on_ground = true;
                c.body.pos.z = 17.0;
            });
        };
        // Landing between the resets
        let mut s = Script::new(Team::Blue);
        s.take_off();
        s.spend_flip();
        s.reset();
        land(&mut s);
        s.push(|g, _| {
            g.cars[0].on_ground = false;
            g.cars[0].body.pos.z = 400.0;
        });
        s.spend_flip();
        s.reset();
        s.musty(true);
        s.goal(6);
        assert_eq!(
            total(&s, &r),
            0.0,
            "landed before the musty: a new play with one reset"
        );
        // Landing after the musty, before the goal
        let s = play(Team::Blue, 2, land);
        assert_eq!(total(&s, &r), 1.0, "may land after the musty");
        let strict = MultiResetMustyGoal {
            car_air_until_goal: true,
            ..reward()
        };
        assert_eq!(total(&s, &strict), 0.0, "car_air_until_goal");
    }

    #[test]
    fn a_wall_touch_mid_play_voids_it() {
        let r = reward();
        let s = play(Team::Blue, 2, |_| {});
        assert_eq!(total(&s, &r), 1.0);
        // The car against the side wall between the resets
        let mut s = Script::new(Team::Blue);
        s.take_off();
        s.spend_flip();
        s.reset();
        s.push(|g, _| {
            let c = &mut g.cars[0];
            c.on_ground = true;
            c.body.pos.x = 4040.0;
        });
        s.push(|g, _| {
            let c = &mut g.cars[0];
            c.on_ground = false;
            c.body.pos.x = 0.0;
        });
        s.spend_flip();
        s.reset();
        s.musty(true);
        s.goal(6);
        assert_eq!(total(&s, &r), 0.0);
    }

    #[test]
    fn the_musty_must_be_a_back_flip_with_the_ball_over_the_roof_that_touches_it() {
        let r = reward();
        // A front flip
        let s = play(Team::Blue, 2, |s| {
            s.events.last_mut().unwrap().details[0].flip_rel_torque = Vec3A::new(0.0, 1.0, 0.0);
        });
        assert_eq!(total(&s, &r), 0.0, "front flip");
        // The ball under the car at the flip
        let mut s = Script::new(Team::Blue);
        s.take_off();
        for _ in 0..2 {
            s.spend_flip();
            s.reset();
        }
        s.push(|g, _| g.ball.pos = g.cars[0].body.pos - Vec3A::new(0.0, 0.0, 150.0));
        s.push(|g, ev| {
            g.cars[0].has_flipped = true;
            ev.details[0].flip_rel_torque = Vec3A::new(0.0, -1.0, 0.0);
            *ev = touched(ev.clone(), 0);
        });
        s.goal(6);
        assert_eq!(total(&s, &r), 0.0, "ball not over the roof");
        // The back flip touches the ball a step later: still the musty
        let mut s = Script::new(Team::Blue);
        s.take_off();
        for _ in 0..2 {
            s.spend_flip();
            s.reset();
        }
        s.musty(false);
        s.push(|_, ev| *ev = touched(quiet(2), 0));
        s.goal(6);
        assert_eq!(total(&s, &r), 1.0, "touch a step after the dodge");
        // ...but not after 0.4 s
        let mut s = Script::new(Team::Blue);
        s.take_off();
        for _ in 0..2 {
            s.spend_flip();
            s.reset();
        }
        s.musty(false);
        for _ in 0..7 {
            s.push(|_, _| {});
        }
        s.push(|_, ev| *ev = touched(quiet(2), 0));
        s.goal(3);
        assert_eq!(total(&s, &r), 0.0, "touch too late");
    }

    #[test]
    fn another_car_touching_after_the_musty_a_late_goal_or_their_goal_pays_nothing() {
        let r = reward();
        let s = play(Team::Blue, 2, |s| {
            s.push(|_, ev| *ev = touched(quiet(2), 1))
        });
        assert_eq!(total(&s, &r), 0.0, "another car's touch");
        let mut s = play(Team::Blue, 2, |s| {
            for _ in 0..50 {
                s.push(|_, _| {});
            }
        });
        assert_eq!(total(&s, &r), 0.0, "goal after goal_window");
        // An own goal (the other team scores)
        s = play(Team::Blue, 2, |_| {});
        s.games.last_mut().unwrap().goal_scored = Some(Team::Orange);
        assert_eq!(total(&s, &r), 0.0, "their goal");
    }

    #[test]
    fn goal_speed_bonus_scales_the_pay() {
        let r = MultiResetMustyGoal {
            goal_speed_bonus: 1.0,
            ..reward()
        };
        // The scripted goal goes in at 3500 uu/s: (3500 - 2778) / (4167 - 2778) of the bonus
        let want = 1.0 + (3500.0 - 2778.0) / (4167.0 - 2778.0);
        assert!((total(&play(Team::Blue, 2, |_| {}), &r) - want).abs() < 1e-4);
    }
}
