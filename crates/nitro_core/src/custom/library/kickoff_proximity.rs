//! Kickoffs, from community GigaLearn bots' rewards (their CommonRewards.h), whose author let them be used
//! (CREDITS.md): being nearer the still ball than any opponent (KickoffProximityReward), a 2v2 version that
//! picks a goer and a cheater (KickoffProximityReward2v2Enhanced) and one that picks between them by player
//! count (KickoffProximityRewardCombined).
//! Changed: nothing.

use crate::custom::prelude::*;

/// The big boost pads (the source's list: the ones 73 uu up).
const BIG_PADS: [Vec3A; 6] = [
    Vec3A::new(-3072.0, -4096.0, 73.0),
    Vec3A::new(3072.0, -4096.0, 73.0),
    Vec3A::new(-3584.0, 0.0, 73.0),
    Vec3A::new(3584.0, 0.0, 73.0),
    Vec3A::new(-3072.0, 4096.0, 73.0),
    Vec3A::new(3072.0, 4096.0, 73.0),
];

/// +1 nearer the ball than every opponent, −1 otherwise (ties too), 0 with no opponent; only while the ball
/// moves slower than 1 uu/s. `skip_near` gives 0 within 200 uu.
fn one_v_one(cur: &GameSnapshot, car: usize, skip_near: bool) -> f32 {
    if cur.ball.vel.length() >= 1.0 {
        return 0.0;
    }
    let mine = cur.cars[car].body.pos.distance(cur.ball.pos);
    let Some(nearest) = opponents(cur, car)
        .map(|other| cur.cars[other].body.pos.distance(cur.ball.pos))
        .min_by(f32::total_cmp)
    else {
        return 0.0;
    };
    if skip_near && mine <= 200.0 {
        0.0
    } else if mine < nearest {
        1.0
    } else {
        -1.0
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum PlayerRole {
    Goer,
    Cheater,
}

/// The team as the 2v2 rewards see it from one car.
struct TeamAnalysis {
    /// The last teammate in the car order (the source's choice; it matters only in 3v3).
    teammate: usize,
    teammate_dist: f32,
    /// f32::MAX with no opponent.
    closest_opponent_dist: f32,
    /// The opponents' average position (zero with none).
    opponent_centre: Vec3A,
}

/// The source's kickoff test for the 2v2 rewards: the ball nearly still, low, on the centre spot.
fn kickoff_active(cur: &GameSnapshot) -> bool {
    let ball = cur.ball.pos;
    cur.ball.vel.length() < 2.0 && ball.z < 150.0 && Vec3A::new(ball.x, ball.y, 0.0).length() < 50.0
}

/// None without a teammate.
fn analyze(cur: &GameSnapshot, car: usize) -> Option<TeamAnalysis> {
    let ball = cur.ball.pos;
    let teammate = teammates(cur, car).last()?;
    let mut closest = f32::MAX;
    let (mut sum, mut count) = (Vec3A::ZERO, 0.0f32);
    for other in opponents(cur, car) {
        let pos = cur.cars[other].body.pos;
        closest = closest.min(pos.distance(ball));
        sum += pos;
        count += 1.0;
    }
    Some(TeamAnalysis {
        teammate,
        teammate_dist: cur.cars[teammate].body.pos.distance(ball),
        closest_opponent_dist: closest,
        opponent_centre: if count > 0.0 {
            sum / count
        } else {
            Vec3A::ZERO
        },
    })
}

/// Goer when the score reaches 0.5: 0.4 nearer the ball than the teammate, 0.3 faster toward it, 0.2 with 10
/// more boost, 0.1 from a different spawn angle (more than 60° apart, not wrapped, as the source has it).
fn role(cur: &GameSnapshot, car: usize, team: &TeamAnalysis) -> PlayerRole {
    let ball = cur.ball.pos;
    let (me, mate) = (&cur.cars[car], &cur.cars[team.teammate]);
    let toward = |c: &CarSnapshot| c.body.vel.dot((ball - c.body.pos).normalize_or_zero());
    let angle = |c: &CarSnapshot| (c.body.pos.y - ball.y).atan2(c.body.pos.x - ball.x);
    let mut score = 0.0;
    if me.body.pos.distance(ball) < team.teammate_dist {
        score += 0.4;
    }
    if toward(me) > toward(mate) {
        score += 0.3;
    }
    if me.boost > mate.boost + 10.0 {
        score += 0.2;
    }
    #[allow(clippy::approx_constant)] // the source's own 3.14159
    let sixty_degrees = 3.14159 / 3.0;
    if (angle(me) - angle(mate)).abs() > sixty_degrees {
        score += 0.1;
    }
    if score >= 0.5 {
        PlayerRole::Goer
    } else {
        PlayerRole::Cheater
    }
}

fn goer(cur: &GameSnapshot, car: usize, team: &TeamAnalysis, goer_reward: f32) -> f32 {
    let me = &cur.cars[car];
    let ball = cur.ball.pos;
    let dist = me.body.pos.distance(ball);
    let base = if dist < team.closest_opponent_dist {
        goer_reward
    } else {
        -goer_reward * 0.5
    };
    let to_ball = (ball - me.body.pos).normalize_or_zero();
    let speed = (me.body.vel.dot(to_ball) / 2300.0).clamp(-0.3, 0.3);
    let boost = if me.boost > 50.0 && dist > 1000.0 {
        0.1
    } else if me.boost < 20.0 && dist > 800.0 {
        -0.15
    } else {
        0.0
    };
    let angle = to_ball.dot(me.body.vel.normalize_or_zero()).max(0.0) * 0.2;
    (base + speed + boost + angle).clamp(-1.5, 1.5)
}

/// The cheater's reward of KickoffProximity2v2Enhanced: where it waits, the boost it can take, readiness
/// to support the goer, seeing ball and opponents together, and not camping in the net; −0.8 to 0.8.
fn cheater(cur: &GameSnapshot, car: usize, team: &TeamAnalysis, rotation_weight: f32) -> f32 {
    let me = &cur.cars[car];
    let (pos, vel, ball) = (me.body.pos, me.body.vel, cur.ball.pos);
    let own = own_net_back(me.team);
    let mate = cur.cars[team.teammate].body.pos;
    let centre = Vec3A::new(0.0, 0.0, 100.0);

    // Where to wait: halfway from the back of the own net to the centre (raised 1.3×), moved toward the
    // opponents and, when the teammate is far from the centre, toward the teammate; kept on the field.
    let base = (own + centre * 1.3) * 0.5;
    let threat = (team.opponent_centre - own).normalize_or_zero() * 200.0;
    let spacing = if mate.distance(centre) > 1500.0 {
        (mate - base).normalize_or_zero() * 300.0
    } else {
        Vec3A::ZERO
    };
    let mut ideal = base + threat * 0.3 + spacing * 0.2;
    ideal.x = ideal.x.clamp(-3000.0, 3000.0);
    ideal.y = ideal.y.clamp(-4000.0, 4000.0);
    ideal.z = ideal.z.max(17.0);
    let to_ideal = pos.distance(ideal);
    let positioning = if to_ideal <= 600.0 {
        0.5 * (1.0 - to_ideal / 600.0)
    } else if to_ideal <= 1200.0 {
        0.5 * (1.0 - (to_ideal - 600.0) / 600.0) * 0.7
    } else if to_ideal <= 2000.0 {
        -0.1 * (to_ideal - 1200.0) / 800.0
    } else {
        -0.3
    };

    // The best big pad: near this car, valued for its corner and its nearness to the ball, plus denying it.
    let best_pad = BIG_PADS.iter().fold(0.0f32, |best, &pad| {
        let reach = 1.0 - (pos.distance(pad) / 1500.0).clamp(0.0, 1.0);
        let corner = pad.x.abs() > 2500.0 && pad.y.abs() > 3500.0;
        let worth = if corner { 0.8 } else { 0.6 }
            * (0.3 + (1.0 - (pad.distance(ball) / 3000.0).clamp(0.0, 1.0)) * 0.7);
        let deny = (1.0 - team.opponent_centre.distance(pad) / 2000.0).clamp(0.0, 0.3);
        best.max(reach * (worth + deny))
    });
    let need = if me.boost < 30.0 {
        1.5
    } else if me.boost > 80.0 {
        0.5
    } else {
        1.0
    };
    let boost = best_pad * need * 0.25;

    // Support: 800 uu from the teammate toward the own net and 600 uu to its side.
    let to_goal = (own - mate).normalize_or_zero();
    let side = Vec3A::new(-to_goal.y, to_goal.x, 0.0).normalize_or_zero();
    let support = mate + to_goal * 800.0 + side * 600.0;
    let ready = 1.0 - (pos.distance(support) / 1000.0).clamp(0.0, 1.0);
    let heading = vel
        .normalize_or_zero()
        .dot((support - pos).normalize_or_zero())
        .max(0.0);
    let rotation = (ready * 0.7 + heading * 0.3) * rotation_weight;

    let sight = (team.opponent_centre - pos)
        .normalize_or_zero()
        .dot((ball - pos).normalize_or_zero());
    let awareness = (sight * 0.5 + 0.5).clamp(0.0, 1.0) * 0.1;

    let to_goal_dist = pos.distance(own);
    let min_dist = if ball.distance(own) < 2000.0 {
        800.0 * 0.7
    } else {
        800.0
    };
    let camping = if to_goal_dist < min_dist {
        -0.4 * (1.0 - to_goal_dist / min_dist)
    } else {
        0.0
    } * 0.05;

    (positioning + boost + rotation + awareness + camping).clamp(-0.8, 0.8)
}

/// Every step while the ball is still (slower than 1 uu/s): +1 when this car is nearer the ball than every
/// opponent, −1 when not (ties too). 0 with the ball moving or no opponent. Meant for 1v1 (there it is
/// zero-sum); in team modes teammates get the same.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KickoffProximity {
    /// true: 0 while this car is within 200 uu of the ball (one source's version); false in the others
    /// bots.
    #[serde(default)]
    pub zero_within_200: bool,
}

impl Reward for KickoffProximity {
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
        one_v_one(cur, car, self.zero_within_200)
    }
}

/// Every step of a 2v2 kickoff (ball still on the centre spot): the car that should go (nearer, faster
/// toward the ball, more boost, the better spawn) gets −0.6 to 1.5 for beating the opponents to it; the other
/// gets −0.8 to 0.8 for waiting in a good spot, near boost and ready to support. 0 without a teammate.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KickoffProximity2v2Enhanced {
    /// The goer's base for being nearer the ball than every opponent (half of it, negative, when not).
    #[serde(default = "goer_reward")]
    pub goer_reward: f32,
    /// Weight of the cheater's readiness to support the goer.
    #[serde(default = "rotation_prep_weight")]
    pub rotation_prep_weight: f32,
}

fn goer_reward() -> f32 {
    1.2
}

fn rotation_prep_weight() -> f32 {
    0.2
}

impl Reward for KickoffProximity2v2Enhanced {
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
        if !kickoff_active(cur) {
            return 0.0;
        }
        let Some(team) = analyze(cur, car) else {
            return 0.0;
        };
        match role(cur, car, &team) {
            PlayerRole::Goer => goer(cur, car, &team, self.goer_reward),
            PlayerRole::Cheater => cheater(cur, car, &team, self.rotation_prep_weight),
        }
    }
}

/// KickoffProximity with 2 cars; with 4, KickoffProximity2v2Enhanced's goer, but a cheater gets only −1 per
/// 5000 uu from the back of its own net (−0.8 at most); 0 with any other number of cars.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KickoffProximityCombined {
    // no settings
}

impl Reward for KickoffProximityCombined {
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
        match cur.cars.len() {
            2 => one_v_one(cur, car, false),
            4 => {
                if !kickoff_active(cur) {
                    return 0.0;
                }
                let Some(team) = analyze(cur, car) else {
                    return 0.0;
                };
                match role(cur, car, &team) {
                    PlayerRole::Goer => goer(cur, car, &team, goer_reward()),
                    PlayerRole::Cheater => {
                        let me = &cur.cars[car];
                        (-me.body.pos.distance(own_net_back(me.team)) / 5000.0).clamp(-0.8, 0.8)
                    }
                }
            }
            _ => 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet};

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    fn mirrored(g: &GameSnapshot) -> GameSnapshot {
        let mut m = g.clone();
        m.ball.pos = as_blue(Team::Orange, m.ball.pos);
        for car in &mut m.cars {
            car.team = car.team.opposite();
            car.body.pos = as_blue(Team::Orange, car.body.pos);
            car.body.vel = as_blue(Team::Orange, car.body.vel);
        }
        m
    }

    #[test]
    fn nearer_than_the_opponent_on_a_still_ball() {
        let r: KickoffProximity = serde_json::from_value(serde_json::json!({})).unwrap();
        let g = game(
            Vec3A::new(0.0, 0.0, 93.15),
            &[
                (Team::Blue, Vec3A::new(0.0, -150.0, 17.0)),
                (Team::Orange, Vec3A::new(0.0, 3000.0, 17.0)),
            ],
        );
        let events = quiet(2);
        assert_eq!(r.value(&g, &g, &events, 0), 1.0);
        assert_eq!(r.value(&g, &g, &events, 1), -1.0);
        let m = mirrored(&g);
        assert_eq!(m.cars[0].team, Team::Orange);
        assert_eq!(r.value(&m, &m, &events, 0), 1.0, "Orange the same as Blue");
        let mut moving = g.clone();
        moving.ball.vel = Vec3A::new(0.0, 5.0, 0.0);
        assert_eq!(r.value(&moving, &moving, &events, 0), 0.0);
        let alone = game(Vec3A::ZERO, &[(Team::Blue, Vec3A::new(0.0, -150.0, 17.0))]);
        assert_eq!(r.value(&alone, &alone, &quiet(1), 0), 0.0);
        let guarded = KickoffProximity {
            zero_within_200: true,
        };
        assert_eq!(guarded.value(&g, &g, &events, 0), 0.0, "within 200 uu");
        assert_eq!(guarded.value(&g, &g, &events, 1), -1.0);
    }

    /// A 2v2 kickoff: Blue's goer on the diagonal spawn, its teammate back; Orange's two the same, further.
    fn kickoff() -> GameSnapshot {
        let mut g = game(
            Vec3A::new(0.0, 0.0, 93.15),
            &[
                (Team::Blue, Vec3A::new(-2048.0, -2560.0, 17.0)),
                (Team::Blue, Vec3A::new(0.0, -4608.0, 17.0)),
                (Team::Orange, Vec3A::new(2048.0, 2900.0, 17.0)),
                (Team::Orange, Vec3A::new(0.0, 4608.0, 17.0)),
            ],
        );
        g.cars[0].body.vel = Vec3A::new(0.0, 400.0, 0.0);
        g.cars[0].boost = 50.0;
        g
    }

    #[test]
    fn the_2v2_goer_is_paid_for_beating_the_opponents_to_the_ball() {
        let r: KickoffProximity2v2Enhanced = serde_json::from_value(serde_json::json!({})).unwrap();
        let g = kickoff();
        let events = quiet(4);
        let team = analyze(&g, 0).unwrap();
        assert_eq!(role(&g, 0, &team), PlayerRole::Goer);
        assert_eq!(role(&g, 1, &analyze(&g, 1).unwrap()), PlayerRole::Cheater);
        let me = &g.cars[0];
        let to_ball = (g.ball.pos - me.body.pos).normalize();
        let speed = (me.body.vel.dot(to_ball) / 2300.0).clamp(-0.3, 0.3);
        let angle = to_ball.dot(me.body.vel.normalize()).max(0.0) * 0.2;
        let paid = r.value(&g, &g, &events, 0);
        assert!(close(paid, 1.2 + speed + angle) && paid < 1.5, "{paid}");
        let m = mirrored(&g);
        assert!(
            close(r.value(&m, &m, &events, 0), paid),
            "Orange the same as Blue"
        );
        assert!(close(
            r.value(&m, &m, &events, 1),
            r.value(&g, &g, &events, 1)
        ));
        let mut moving = g.clone();
        moving.ball.vel.x = 10.0;
        assert_eq!(r.value(&moving, &moving, &events, 0), 0.0);
        let solo = game(
            Vec3A::new(0.0, 0.0, 93.15),
            &[
                (Team::Blue, Vec3A::new(0.0, -2000.0, 17.0)),
                (Team::Orange, Vec3A::new(0.0, 2000.0, 17.0)),
            ],
        );
        assert_eq!(r.value(&solo, &solo, &quiet(2), 0), 0.0, "1v1: no teammate");
    }

    #[test]
    fn the_2v2_cheater_is_paid_for_a_good_spot_within_its_range() {
        let r = KickoffProximity2v2Enhanced {
            goer_reward: 1.2,
            rotation_prep_weight: 0.2,
        };
        let g = kickoff();
        let events = quiet(4);
        let waiting = r.value(&g, &g, &events, 1);
        assert!((-0.8..=0.8).contains(&waiting) && waiting != 0.0);
        // Its spot: halfway out of the net, a little toward the opponents and the far-out teammate.
        let mut there = g.clone();
        let own = Vec3A::new(0.0, -6000.0, GOAL_HEIGHT / 2.0);
        let base = (own + Vec3A::new(0.0, 0.0, 130.0)) * 0.5;
        let centre = (g.cars[2].body.pos + g.cars[3].body.pos) / 2.0;
        let ideal = base
            + (centre - own).normalize() * 60.0
            + (g.cars[0].body.pos - base).normalize() * 60.0;
        there.cars[1].body.pos = Vec3A::new(ideal.x, ideal.y.max(-4000.0), ideal.z.max(17.0));
        assert!(r.value(&there, &there, &events, 1) > waiting);
    }

    #[test]
    fn combined_picks_by_the_number_of_cars() {
        let r: KickoffProximityCombined = serde_json::from_value(serde_json::json!({})).unwrap();
        let one = game(
            Vec3A::new(0.0, 0.0, 93.15),
            &[
                (Team::Blue, Vec3A::new(0.0, -150.0, 17.0)),
                (Team::Orange, Vec3A::new(0.0, 3000.0, 17.0)),
            ],
        );
        assert_eq!(r.value(&one, &one, &quiet(2), 0), 1.0, "no 200 uu guard");
        let g = kickoff();
        let full = KickoffProximity2v2Enhanced {
            goer_reward: 1.2,
            rotation_prep_weight: 0.2,
        };
        assert!(close(
            r.value(&g, &g, &quiet(4), 0),
            full.value(&g, &g, &quiet(4), 0)
        ));
        let back = r.value(&g, &g, &quiet(4), 1);
        assert!(close(
            back,
            -g.cars[1].body.pos.distance(own_net_back(Team::Blue)) / 5000.0
        ));
        let m = mirrored(&g);
        assert!(close(r.value(&m, &m, &quiet(4), 1), back));
        let mut three = g.clone();
        three.cars.pop();
        assert_eq!(r.value(&three, &three, &quiet(3), 0), 0.0);
    }
}
