//! Team play: one definition of a pass, a double commit, a net left empty and a kickoff's goers, shared by the
//! team rewards (`pass_completed`, `double_commit`, `last_man`, `kickoff_roles`).

use rocketsim::Vec3A;

use crate::snapshot::{GameSnapshot, StepEvents, Team};

/// A pass: the next touch is a teammate's within this many seconds of the passer's ...
pub const PASS_SECONDS: f32 = 3.0;
/// ... with the ball at least this far (uu) from where it was at the passer's touch.
pub const PASS_MIN_TRAVEL: f32 = 500.0;
/// Committing: within this distance of the ball (uu) ...
pub const COMMIT_DISTANCE: f32 = 800.0;
/// ... and closing on it at this speed or more (uu/s, the car's velocity toward the ball).
pub const COMMIT_SPEED: f32 = 500.0;
/// At a kickoff's first touch, a car went for the ball if it is this near it (uu) ...
pub const KICKOFF_GO_DISTANCE: f32 = 500.0;
/// ... or closing on it at this speed or more (uu/s).
pub const KICKOFF_GO_SPEED: f32 = 1200.0;

fn attack_sign(team: Team) -> f32 {
    match team {
        Team::Blue => 1.0,
        Team::Orange => -1.0,
    }
}

/// The car shares its team with another car.
pub fn has_teammate(game: &GameSnapshot, car: usize) -> bool {
    let team = game.cars[car].team;
    game.cars
        .iter()
        .enumerate()
        .any(|(other, c)| other != car && c.team == team)
}

/// The car is going for the ball: alive, within `distance` of it and closing on it at `speed` or more.
pub fn committing(game: &GameSnapshot, car: usize, distance: f32, speed: f32) -> bool {
    let me = &game.cars[car];
    let offset = game.ball.pos - me.body.pos;
    let gap = offset.length();
    !me.is_demoed && gap <= distance && me.body.vel.dot(offset / gap.max(1e-3)) >= speed
}

/// The car is committing while a teammate nearer the ball (or as near, listed first) is too: the one of a
/// double commit that should have let its teammate go.
pub fn double_commit_charged(game: &GameSnapshot, car: usize, distance: f32, speed: f32) -> bool {
    if !committing(game, car, distance, speed) {
        return false;
    }
    let me = &game.cars[car];
    let gap = me.body.pos.distance(game.ball.pos);
    game.cars.iter().enumerate().any(|(other, mate)| {
        if other == car || mate.team != me.team || !committing(game, other, distance, speed) {
            return false;
        }
        let theirs = mate.body.pos.distance(game.ball.pos);
        theirs < gap || (theirs == gap && other < car)
    })
}

/// No car of `team` that is not demolished is between the ball and its own goal (by y).
pub fn nobody_back(game: &GameSnapshot, team: Team) -> bool {
    let sign = attack_sign(team);
    game.cars
        .iter()
        .filter(|c| c.team == team && !c.is_demoed)
        .all(|c| c.body.pos.y * sign > game.ball.pos.y * sign)
}

/// The car of `team` nearest its own goal line (not demolished; the first listed on a tie).
pub fn deepest(game: &GameSnapshot, team: Team) -> Option<usize> {
    let sign = attack_sign(team);
    game.cars
        .iter()
        .enumerate()
        .filter(|(_, c)| c.team == team && !c.is_demoed)
        .min_by(|(_, a), (_, b)| (a.body.pos.y * sign).total_cmp(&(b.body.pos.y * sign)))
        .map(|(car, _)| car)
}

/// The car went for the kickoff's ball (read at the kickoff's first touch): near it or closing on it fast.
pub fn went_for_kickoff(game: &GameSnapshot, car: usize) -> bool {
    let me = &game.cars[car];
    let offset = game.ball.pos - me.body.pos;
    let gap = offset.length();
    !me.is_demoed
        && (gap <= KICKOFF_GO_DISTANCE
            || me.body.vel.dot(offset / gap.max(1e-3)) >= KICKOFF_GO_SPEED)
}

/// The cars of `team` that went for the kickoff's ball, nearest the ball first.
pub fn kickoff_goers(game: &GameSnapshot, team: Team) -> Vec<usize> {
    let mut goers: Vec<usize> = (0..game.cars.len())
        .filter(|&c| game.cars[c].team == team && went_for_kickoff(game, c))
        .collect();
    let gap = |c: usize| game.cars[c].body.pos.distance(game.ball.pos);
    goers.sort_by(|&a, &b| gap(a).total_cmp(&gap(b)));
    goers
}

/// The car went for the kickoff's ball while a teammate nearer it went too: one of a double go to charge.
pub fn kickoff_charged(game: &GameSnapshot, car: usize) -> bool {
    let goers = kickoff_goers(game, game.cars[car].team);
    goers.len() >= 2 && goers[1..].contains(&car)
}

/// Follows whether a kickoff is in progress (the ball still on the centre spot, untouched since); `reset` at
/// every episode's start.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KickoffWatch {
    live: bool,
}

impl KickoffWatch {
    /// The numbers a reward keeps for it per car.
    pub const MEMORY: usize = 1;

    pub fn reset(&mut self) {
        self.live = false;
    }

    pub fn from_memory(memory: &[f32]) -> Self {
        Self {
            live: memory[0] != 0.0,
        }
    }

    pub fn to_memory(self, memory: &mut [f32]) {
        memory[0] = f32::from(u8::from(self.live));
    }

    /// The step that ended in `game`: true when it holds the first touch of a kickoff.
    pub fn step(&mut self, game: &GameSnapshot, events: &StepEvents) -> bool {
        let touched = events.cars.iter().any(|e| e.touched_ball);
        let ended = self.live && touched;
        let still =
            game.ball.pos.x == 0.0 && game.ball.pos.y == 0.0 && game.ball.vel == Vec3A::ZERO;
        self.live = !touched && (self.live || still);
        ended
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct LastTouch {
    car: usize,
    /// Seconds since that touch.
    seconds: f32,
    /// The ball's position at the end of the touch's step.
    at: Vec3A,
}

/// A completed pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pass {
    pub passer: usize,
    pub receiver: usize,
}

/// Follows the touches of an episode and finds the passes; `reset` at every episode's start.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Passing {
    last: Option<LastTouch>,
}

impl Passing {
    /// The numbers a reward keeps for it per car (`to_memory`, `from_memory`).
    pub const MEMORY: usize = 5;

    pub fn reset(&mut self) {
        self.last = None;
    }

    /// As a reward's memory holds it: all 0 is no touch yet.
    pub fn from_memory(memory: &[f32]) -> Self {
        let last = (memory[0] >= 1.0).then(|| LastTouch {
            car: memory[0] as usize - 1,
            seconds: memory[1],
            at: Vec3A::new(memory[2], memory[3], memory[4]),
        });
        Self { last }
    }

    pub fn to_memory(&self, memory: &mut [f32]) {
        match self.last {
            Some(t) => {
                memory.copy_from_slice(&[t.car as f32 + 1.0, t.seconds, t.at.x, t.at.y, t.at.z])
            }
            None => memory.fill(0.0),
        }
    }

    /// The step from the last one to `game`: its touches up to any goal, in the order of their first tick,
    /// each a pass when it is a teammate's of the touch before within `max_seconds`, the ball `min_travel` or
    /// more from there.
    pub fn step(
        &mut self,
        game: &GameSnapshot,
        events: &StepEvents,
        max_seconds: f32,
        min_travel: f32,
        mut found: impl FnMut(Pass),
    ) {
        if let Some(last) = &mut self.last {
            last.seconds += events.step_seconds;
        }
        let mut touches: Vec<(u64, usize)> = events
            .cars
            .iter()
            .enumerate()
            // A touch after the step's goal is none: the ball has exploded.
            .filter(|(_, e)| e.touched_ball_by_goal())
            .map(|(car, e)| (e.first_touch_tick.unwrap_or(0), car))
            .collect();
        touches.sort_unstable();
        for (_, car) in touches {
            if let Some(last) = self.last {
                let same_team =
                    game.cars.get(last.car).map(|c| c.team) == Some(game.cars[car].team);
                if last.car != car
                    && same_team
                    && last.seconds <= max_seconds
                    && last.at.distance(game.ball.pos) >= min_travel
                {
                    found(Pass {
                        passer: last.car,
                        receiver: car,
                    });
                }
            }
            self.last = Some(LastTouch {
                car,
                seconds: 0.0,
                at: game.ball.pos,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet, touched};

    const Z: f32 = 17.0;

    /// 2v2: Blue cars 0 and 1, Orange 2 and 3, the ball at the centre.
    fn two_v_two(blue: [Vec3A; 2]) -> GameSnapshot {
        game(
            Vec3A::new(0.0, 0.0, 93.15),
            &[
                (Team::Blue, blue[0]),
                (Team::Blue, blue[1]),
                (Team::Orange, Vec3A::new(0.0, 3000.0, Z)),
                (Team::Orange, Vec3A::new(0.0, 4500.0, Z)),
            ],
        )
    }

    fn passes(steps: &[(GameSnapshot, Vec<usize>)], seconds: f32) -> Vec<Pass> {
        let mut passing = Passing::default();
        let mut found = Vec::new();
        for (g, touchers) in steps {
            let mut events = quiet(g.cars.len());
            events.step_seconds = seconds;
            for &car in touchers {
                events = touched(events, car);
            }
            passing.step(g, &events, PASS_SECONDS, PASS_MIN_TRAVEL, |p| found.push(p));
        }
        found
    }

    fn at_ball(mut g: GameSnapshot, ball: Vec3A) -> GameSnapshot {
        g.ball.pos = ball;
        g
    }

    #[test]
    fn a_pass_is_a_teammates_next_touch_soon_and_far() {
        let g = two_v_two([Vec3A::new(0.0, -500.0, Z), Vec3A::new(1000.0, 0.0, Z)]);
        let here = Vec3A::new(0.0, 0.0, 93.15);
        let there = Vec3A::new(800.0, 300.0, 93.15);
        let pass = |touchers: [Vec<usize>; 3], far: Vec3A, dt: f32| {
            passes(
                &[
                    (at_ball(g.clone(), here), touchers[0].clone()),
                    (at_ball(g.clone(), far), touchers[1].clone()),
                    (at_ball(g.clone(), far), touchers[2].clone()),
                ],
                dt,
            )
        };
        let one = vec![Pass {
            passer: 0,
            receiver: 1,
        }];
        assert_eq!(pass([vec![0], vec![], vec![1]], there, 0.1), one);
        assert_eq!(
            pass([vec![0], vec![], vec![0]], there, 0.1),
            vec![],
            "same car"
        );
        assert_eq!(
            pass([vec![0], vec![2], vec![1]], there, 0.1),
            vec![],
            "opponent between"
        );
        assert_eq!(
            pass([vec![0], vec![], vec![1]], there, 1.6),
            vec![],
            "over 3 s"
        );
        let near = Vec3A::new(300.0, 300.0, 93.15);
        assert_eq!(
            pass([vec![0], vec![], vec![1]], near, 0.1),
            vec![],
            "under 500 uu"
        );
        assert_eq!(
            pass([vec![0], vec![], vec![3]], there, 0.1),
            vec![],
            "to an opponent"
        );
        // Through a reward's memory, step by step, the same.
        let mut memory = [0.0; Passing::MEMORY];
        let mut found = Vec::new();
        for (ball, who) in [(here, Some(0)), (there, None), (there, Some(1))] {
            let mut p = Passing::from_memory(&memory);
            let mut events = quiet(4);
            if let Some(car) = who {
                events = touched(events, car);
            }
            p.step(
                &at_ball(g.clone(), ball),
                &events,
                PASS_SECONDS,
                PASS_MIN_TRAVEL,
                |x| found.push(x),
            );
            p.to_memory(&mut memory);
        }
        assert_eq!(found, one);
    }

    #[test]
    fn touches_in_one_step_follow_their_first_tick() {
        let g = two_v_two([Vec3A::new(0.0, -500.0, Z), Vec3A::new(1000.0, 0.0, Z)]);
        let mut passing = Passing::default();
        let mut events = touched(touched(quiet(4), 1), 0);
        events.cars[0].first_touch_tick = Some(9);
        events.cars[1].first_touch_tick = Some(4);
        passing.step(&g, &events, PASS_SECONDS, PASS_MIN_TRAVEL, |_| {
            panic!("same spot")
        });
        assert_eq!(passing.last.map(|t| t.car), Some(0), "car 0 touched last");
    }

    #[test]
    fn a_touch_after_the_goal_is_no_pass() {
        // Car 0 shoots from afar; on the step the ball goes in, car 1 touches it only after the goal tick
        // (in Rocket League the ball has exploded by then).
        let g = two_v_two([Vec3A::new(0.0, -500.0, Z), Vec3A::new(1000.0, 0.0, Z)]);
        let mut passing = Passing::default();
        passing.step(
            &g,
            &touched(quiet(4), 0),
            PASS_SECONDS,
            PASS_MIN_TRAVEL,
            |_| {},
        );
        let mut events = quiet(4);
        events.cars[1].add_tick_after_goal(true);
        let mut found = Vec::new();
        passing.step(
            &at_ball(g.clone(), Vec3A::new(800.0, 5200.0, 93.15)),
            &events,
            PASS_SECONDS,
            PASS_MIN_TRAVEL,
            |p| found.push(p),
        );
        assert_eq!(found, vec![]);
    }

    #[test]
    fn double_commits_charge_the_farther_car_and_count_once() {
        let toward = |pos: Vec3A| -pos.normalize() * 1000.0;
        let a = Vec3A::new(0.0, -400.0, Z);
        let b = Vec3A::new(600.0, 0.0, Z);
        let mut g = two_v_two([a, b]);
        g.cars[0].body.vel = toward(a);
        g.cars[1].body.vel = toward(b);
        assert!(committing(&g, 0, COMMIT_DISTANCE, COMMIT_SPEED));
        assert!(
            !double_commit_charged(&g, 0, COMMIT_DISTANCE, COMMIT_SPEED),
            "nearer"
        );
        assert!(
            double_commit_charged(&g, 1, COMMIT_DISTANCE, COMMIT_SPEED),
            "farther"
        );
        let mut slow = g.clone();
        slow.cars[1].body.vel *= 0.4;
        assert!(
            !double_commit_charged(&slow, 1, COMMIT_DISTANCE, COMMIT_SPEED),
            "not closing fast"
        );
        let mut demoed = g.clone();
        demoed.cars[0].is_demoed = true;
        assert!(!double_commit_charged(
            &demoed,
            1,
            COMMIT_DISTANCE,
            COMMIT_SPEED
        ));
    }

    #[test]
    fn nobody_back_and_the_deepest_car() {
        let g = two_v_two([Vec3A::new(0.0, 500.0, Z), Vec3A::new(0.0, 200.0, Z)]);
        assert!(nobody_back(&g, Team::Blue));
        assert_eq!(deepest(&g, Team::Blue), Some(1));
        assert!(!nobody_back(&g, Team::Orange), "Orange is behind the ball");
        assert_eq!(
            deepest(&g, Team::Orange),
            Some(3),
            "Orange's deepest is nearest +y"
        );
        let mut back = g.clone();
        back.cars[1].body.pos.y = -100.0;
        assert!(!nobody_back(&back, Team::Blue));
        let mut demoed = back.clone();
        demoed.cars[1].is_demoed = true;
        assert!(
            nobody_back(&demoed, Team::Blue),
            "the one back is demolished"
        );
        assert_eq!(deepest(&demoed, Team::Blue), Some(0));
    }

    #[test]
    fn a_kickoff_counts_its_goers_at_the_first_touch() {
        let start = two_v_two([Vec3A::new(-2000.0, -2500.0, Z), Vec3A::new(0.0, -4500.0, Z)]);
        let mut touch = start.clone();
        touch.ball.vel = Vec3A::new(0.0, 500.0, 0.0);
        touch.cars[0].body.pos = Vec3A::new(-100.0, -150.0, Z);
        let fast = |from: Vec3A| (Vec3A::new(0.0, 0.0, 93.15) - from).normalize() * 1500.0;
        touch.cars[2].body.pos = Vec3A::new(0.0, -2000.0, Z);
        touch.cars[2].body.vel = fast(touch.cars[2].body.pos); // Orange's car 2 is far but fast: it went
        // Per team: (teams counted, double goes, no goes) at the kickoff's first touch.
        let run = |start: &GameSnapshot, touch: &GameSnapshot| {
            let mut watch = KickoffWatch::default();
            let mut counts = (0, 0, 0);
            for (state, events) in [
                (start, quiet(4)),
                (touch, touched(quiet(4), 0)),
                (touch, touched(quiet(4), 1)),
            ] {
                if watch.step(state, &events) {
                    for team in [Team::Blue, Team::Orange] {
                        let goers = kickoff_goers(state, team).len();
                        counts.0 += 1;
                        counts.1 += u32::from(goers >= 2);
                        counts.2 += u32::from(goers == 0);
                    }
                }
            }
            counts
        };
        // Blue: car 0 at the ball, car 1 back; Orange: 2 fast but car 3 back, at 3000 and 4500: no double go.
        assert_eq!(
            run(&start, &touch),
            (2, 0, 0),
            "the second touch is no kickoff"
        );
        assert!(!kickoff_charged(&touch, 0) && !kickoff_charged(&touch, 1));
        let mut double = touch.clone();
        double.cars[1].body.pos = Vec3A::new(300.0, -1500.0, Z);
        double.cars[1].body.vel = fast(double.cars[1].body.pos);
        assert_eq!(run(&start, &double), (2, 1, 0));
        assert!(
            !kickoff_charged(&double, 0) && kickoff_charged(&double, 1),
            "the farther goer"
        );
        let mut none = touch.clone();
        none.cars[2].body.vel = Vec3A::ZERO;
        assert_eq!(run(&start, &none), (2, 0, 1), "Orange: nobody went");
        let mut off = start.clone();
        off.ball.pos.x = 50.0;
        assert_eq!(
            run(&off, &touch),
            (0, 0, 0),
            "not from the centre spot: no kickoff"
        );
    }

    #[test]
    fn one_v_one_has_no_teammates() {
        let g = game(
            Vec3A::new(0.0, 0.0, 93.15),
            &[
                (Team::Blue, Vec3A::new(0.0, 500.0, Z)),
                (Team::Orange, Vec3A::new(0.0, 3000.0, Z)),
            ],
        );
        assert!(!has_teammate(&g, 0) && !has_teammate(&g, 1));
        assert!(!double_commit_charged(&g, 0, COMMIT_DISTANCE, COMMIT_SPEED));
    }
}
