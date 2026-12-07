//! Dummy players for lesson games. A specialist learned its move alone, so in a lesson game
//! the cars other than the learning car must not play: they drive themselves to the places players take
//! around a play (opponents goal-side of the ball and off its line to their goal, teammates behind it toward
//! theirs), keep clear of the ball, of its flight and of the learning car, and stay on their wheels. The
//! learning car sees a full field that moves as in a game, and nothing in it touches the play.

use rocketsim::Vec3A;

use crate::snapshot::{Controls, GameSnapshot, Team};

/// Half the field's width and length a dummy keeps inside (uu).
const FIELD_X: f32 = 3600.0;
const FIELD_Y: f32 = 4700.0;
const GOAL_Y: f32 = 5120.0;
/// A dummy keeps at least this far from the ball and from the learning car (uu).
pub const BALL_CLEAR: f32 = 1500.0;
pub const LEARNER_CLEAR: f32 = 1100.0;
/// It also keeps this far to the side of where the ball will be in the next `PATH_SECONDS`.
const PATH_CLEAR: f32 = 1000.0;
const PATH_SECONDS: f32 = 1.5;
/// Close enough to its spot to stop there.
const ARRIVED: f32 = 300.0;

/// The goal `team` defends: Blue −Y, Orange +Y.
fn own_goal(team: Team) -> Vec3A {
    Vec3A::new(0.0, if team == Team::Blue { -GOAL_Y } else { GOAL_Y }, 0.0)
}

fn flat(v: Vec3A) -> Vec3A {
    Vec3A::new(v.x, v.y, 0.0)
}

fn clamp_field(p: Vec3A) -> Vec3A {
    Vec3A::new(
        p.x.clamp(-FIELD_X, FIELD_X),
        p.y.clamp(-FIELD_Y, FIELD_Y),
        0.0,
    )
}

/// `p`, moved straight away from `from` until it is `clear` from it.
fn keep_clear(p: Vec3A, from: Vec3A, clear: f32, fallback: Vec3A) -> Vec3A {
    let off = p - from;
    if off.length() >= clear {
        return p;
    }
    from + off.normalize_or(fallback) * clear
}

/// Where dummy `car` goes now: its place in the play, kept clear of the ball, its flight and the learning
/// car `learner`.
pub fn spot(snap: &GameSnapshot, car: usize, learner: usize) -> Vec3A {
    let team = snap.cars[car].team;
    let ball = flat(snap.ball.pos);
    let goal = own_goal(team);
    let back = (goal - ball).normalize_or(Vec3A::new(0.0, goal.y.signum(), 0.0));
    let side = Vec3A::new(-back.y, back.x, 0.0);
    // Its rank among its team's dummies, so two or three of them spread out, the next one further back.
    let rank = (0..car)
        .filter(|&c| c != learner && snap.cars[c].team == team)
        .count();
    let alternate = if rank % 2 == 0 { 1.0 } else { -1.0 };
    let r = rank as f32;
    let target = if team == snap.cars[learner].team {
        // A teammate: behind the play, toward the middle of the field, the next one further back.
        let inward = if ball.x > 0.0 { -1.0 } else { 1.0 };
        ball + back * (2300.0 + 1000.0 * r) + side * (1300.0 * inward * alternate * back.y.signum())
    } else {
        // An opponent: goal-side of the ball, off its straight line to the goal (as a defender covering
        // a post), the next one further back on the other side.
        ball + back * (2000.0 + 1100.0 * r) + side * (1200.0 * alternate)
    };
    let mut target = clamp_field(target);
    // Out of the ball's straight flight for the next moments (a flick or shot toward this spot).
    let vel = flat(snap.ball.vel);
    let speed = vel.length();
    if speed > 300.0 {
        let along_unit = vel / speed;
        let along = (target - ball).dot(along_unit);
        if along > 0.0 && along < speed * PATH_SECONDS + PATH_CLEAR {
            let nearest = ball + along_unit * along;
            let off = target - nearest;
            if off.length() < PATH_CLEAR {
                let away = off.normalize_or(Vec3A::new(along_unit.y, -along_unit.x, 0.0));
                target = nearest + away * PATH_CLEAR;
            }
        }
    }
    let fallback = side * alternate;
    let learner_at = flat(snap.cars[learner].body.pos);
    // Both clearances, the ball's last: near a wall one can push the spot back toward the other.
    for _ in 0..3 {
        target = settle(
            keep_clear(target, learner_at, LEARNER_CLEAR, fallback),
            learner_at,
            LEARNER_CLEAR,
        );
        target = settle(
            keep_clear(target, ball, BALL_CLEAR, fallback),
            ball,
            BALL_CLEAR,
        );
    }
    target
}

/// `p` inside the field and `clear` from `from`: pushed against a wall, it slides along the wall away from
/// `from` (a defender beside its goal when the ball is near it), to the other side in a corner.
fn settle(p: Vec3A, from: Vec3A, clear: f32) -> Vec3A {
    let p = clamp_field(p);
    if p.distance(from) >= clear {
        return p;
    }
    let (dx, dy) = (p.x - from.x, p.y - from.y);
    let (across, along) = if (p.y.abs() - FIELD_Y).abs() < 1.0 {
        ((clear * clear - dy * dy).max(0.0).sqrt(), true)
    } else {
        ((clear * clear - dx * dx).max(0.0).sqrt(), false)
    };
    let slid = |sign: f32| {
        if along {
            Vec3A::new(from.x + sign * across, p.y, 0.0)
        } else {
            Vec3A::new(p.x, from.y + sign * across, 0.0)
        }
    };
    let away = if along { dx } else { dy };
    let sign = if away == 0.0 { 1.0 } else { away.signum() };
    let first = slid(sign);
    if first.x.abs() <= FIELD_X && first.y.abs() <= FIELD_Y {
        first
    } else {
        clamp_field(slid(-sign))
    }
}

/// How dummy `car` drives toward its `spot` this step: on the floor, boosting on long straight runs,
/// slowing as it arrives, then turning to face the ball. Never jumps.
pub fn controls(snap: &GameSnapshot, car: usize, learner: usize) -> Controls {
    let me = &snap.cars[car];
    if me.is_demoed {
        return Controls::default();
    }
    let body = &me.body;
    if !me.on_ground {
        // Off a bump or a wall: level out (pitch and roll toward the floor) and land.
        let up = body.rot.transpose() * Vec3A::Z;
        return Controls {
            pitch: (-up.x * 2.0).clamp(-1.0, 1.0),
            roll: (up.y * 2.0).clamp(-1.0, 1.0),
            ..Controls::default()
        };
    }
    let target = spot(snap, car, learner);
    let local = body.rot.transpose() * (target - body.pos);
    let distance = Vec3A::new(local.x, local.y, 0.0).length();
    let forward_speed = body.vel.dot(body.forward());
    if distance < ARRIVED {
        // In place: face the ball, creeping round if it is behind, otherwise come to rest.
        let ball = body.rot.transpose() * (snap.ball.pos - body.pos);
        let facing = ball.y.atan2(ball.x);
        let creep = facing.abs() > 0.6;
        return Controls {
            throttle: if creep {
                0.4
            } else {
                (-forward_speed / 500.0).clamp(-1.0, 1.0)
            },
            steer: (facing * 2.0).clamp(-1.0, 1.0),
            ..Controls::default()
        };
    }
    let angle = local.y.atan2(local.x);
    // Slower the nearer the spot, as a player taking a place rather than racing to it.
    let wanted = (distance * 1.0).clamp(400.0, 2000.0);
    let behind = angle.abs() > 2.4 && distance < 1200.0;
    let throttle = if behind {
        -1.0
    } else if forward_speed > wanted {
        -0.3
    } else {
        1.0
    };
    let steer = if behind {
        -(angle.signum()) * (std::f32::consts::PI - angle.abs()).min(1.0)
    } else {
        (angle * 2.5).clamp(-1.0, 1.0)
    };
    Controls {
        throttle,
        steer,
        boost: distance > 2500.0 && angle.abs() < 0.3 && forward_speed < wanted && me.boost > 15.0,
        handbrake: angle.abs() > 1.7 && forward_speed > 700.0 && !behind,
        ..Controls::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::{Body, CarSnapshot};
    use rocketsim::Mat3A;

    fn car(team: Team, x: f32, y: f32) -> CarSnapshot {
        CarSnapshot {
            team,
            body: Body {
                pos: Vec3A::new(x, y, 17.0),
                ..Body::RESTING
            },
            on_ground: true,
            boost: 50.0,
            ..CarSnapshot::default()
        }
    }

    fn game(cars: Vec<CarSnapshot>, ball: Vec3A, ball_vel: Vec3A) -> GameSnapshot {
        let mut snap = GameSnapshot {
            cars,
            ..GameSnapshot::default()
        };
        snap.ball.pos = ball;
        snap.ball.vel = ball_vel;
        snap
    }

    #[test]
    fn dummies_take_places_clear_of_the_ball_its_flight_and_the_learner() {
        let mut rng = fastrand::Rng::with_seed(3);
        let (mut cases, mut near_learner) = (0, 0);
        for _ in 0..2000 {
            let per_side = rng.usize(1..=3);
            let mut cars = Vec::new();
            for _ in 0..per_side {
                for team in [Team::Blue, Team::Orange] {
                    cars.push(car(
                        team,
                        rng.f32() * 7000.0 - 3500.0,
                        rng.f32() * 9000.0 - 4500.0,
                    ));
                }
            }
            let ball = Vec3A::new(
                rng.f32() * 6000.0 - 3000.0,
                rng.f32() * 8000.0 - 4000.0,
                93.0,
            );
            let vel = Vec3A::new(
                rng.f32() * 3000.0 - 1500.0,
                rng.f32() * 3000.0 - 1500.0,
                0.0,
            );
            let snap = game(cars, ball, vel);
            let learner = 2 * rng.usize(..per_side);
            for c in (0..snap.cars.len()).filter(|&c| c != learner) {
                let s = spot(&snap, c, learner);
                assert!(s.x.abs() <= FIELD_X && s.y.abs() <= FIELD_Y, "{s:?}");
                // Clamping to the field can bring a spot back nearer in a corner; never right on the play.
                assert!(
                    s.distance(flat(ball)) > 0.6 * BALL_CLEAR,
                    "{s:?} near the ball {ball:?}"
                );
                let learner_at = flat(snap.cars[learner].body.pos);
                cases += 1;
                near_learner += usize::from(s.distance(learner_at) < 0.5 * LEARNER_CLEAR);
            }
        }
        // Near a wall with the learner and the ball close together, the ball's clearance wins.
        assert!(
            near_learner * 200 < cases,
            "{near_learner} of {cases} near the learner"
        );
    }

    #[test]
    fn an_opponent_stays_goal_side_and_a_teammate_behind_the_play() {
        // Blue learner with the ball at midfield; Orange defends +Y, Blue -Y.
        let cars = vec![
            car(Team::Blue, 0.0, -200.0),
            car(Team::Orange, 0.0, 3000.0),
            car(Team::Blue, -2000.0, -3000.0),
            car(Team::Orange, 2000.0, 4000.0),
        ];
        let snap = game(cars, Vec3A::new(0.0, 0.0, 93.0), Vec3A::ZERO);
        let (opponent, teammate, second) =
            (spot(&snap, 1, 0), spot(&snap, 2, 0), spot(&snap, 3, 0));
        assert!(
            opponent.y > 1500.0 && opponent.x.abs() > 800.0,
            "{opponent:?}"
        );
        assert!(teammate.y < -1500.0, "{teammate:?}");
        assert!(
            second.y > opponent.y && second.x * opponent.x < 0.0,
            "{second:?} {opponent:?}"
        );
    }

    #[test]
    fn a_dummy_drives_toward_its_spot_and_never_jumps() {
        let mut cars = vec![
            car(Team::Blue, 0.0, -200.0),
            car(Team::Orange, 0.0, -3000.0),
        ];
        // The opponent faces +X (its right is +Y); its spot is far up the field (+Y), to its right.
        cars[1].body.rot = Mat3A::IDENTITY;
        let snap = game(cars, Vec3A::new(0.0, 0.0, 93.0), Vec3A::ZERO);
        let c = controls(&snap, 1, 0);
        assert!(!c.jump && c.throttle > 0.0 && c.steer > 0.5, "{c:?}");
    }
}
