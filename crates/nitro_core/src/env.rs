//! One arena plus everything needed to run episodes in it.

use std::sync::Arc;
use std::time::{Duration, Instant};

use rocketsim::{Mat3A, Vec3A};

use crate::actions::{ActionTable, MaskRule};
use crate::ball_prediction::BallPath;
use crate::capture::Capture;
use crate::lessons::Lessons;
use crate::mechanics::Mechanics;
use crate::obs::ObsKind;
use crate::outside::{Driver, SharedLink};
use crate::rewards::{RewardSet, RewardStats, RewardTerm};
use crate::setters::{SetterKind, SetterMix};
use crate::sim::Sim;
use crate::snapshot::{Body, CarSnapshot, Controls, GameSnapshot, MAX_CARS, StepEvents, Team};
use crate::terminals::{Ending, EpisodeClock, TerminalConfig};

const TICK_RATE: f32 = 120.0;
/// When the ball's position is recorded after the episode's first touch (kickoff outcome).
const AFTER_TOUCH_TICKS: u32 = 240;
/// RocketSim's kickoff spots as (|x|, |y|) and their class: the two diagonal ones, the two off-centre ones
/// and the one straight back (Orange's are Blue's mirrored through the centre).
const KICKOFF_SPOTS: [(f32, f32, i8); 3] = [
    (2048.0, 2560.0, KICKOFF_DIAGONAL),
    (256.0, 3840.0, KICKOFF_OFF_CENTRE),
    (0.0, 4608.0, KICKOFF_BACK),
];
pub const KICKOFF_DIAGONAL: i8 = 0;
pub const KICKOFF_OFF_CENTRE: i8 = 1;
pub const KICKOFF_BACK: i8 = 2;
/// A car within this (uu, across the floor) of a spot started there: above the kickoff setter's largest fuzz
/// (300) and below half the gap between the off-centre and back spots (809 / 2), so fuzz never mixes classes.
const KICKOFF_SPOT_REACH: f32 = 400.0;

/// Settings shared by every environment of a pool.
pub struct EnvRules {
    pub team_size: usize,
    pub opponents: bool,
    pub tick_skip: u32,
    /// Ticks between deciding on an action and the action taking effect (0..tick_skip).
    pub action_delay: u32,
    pub obs: ObsKind,
    /// Players per team the observation has places for (0 = the game's own).
    pub obs_team_size: usize,
    /// The ball prediction's times as decisions ahead (`ball_prediction::decisions`); empty = off.
    pub ball_prediction: Vec<u32>,
    /// How many decisions ahead the games predict the ball: the furthest any reader of it needs (this
    /// observation, another model's view); 0 = no prediction.
    pub prediction_len: u32,
    pub masks: MaskRule,
    pub terminals: TerminalConfig,
    pub rewards: Vec<RewardTerm>,
    pub setters: SetterMix,
    pub actions: ActionTable,
    /// Each episode every car takes a random place among its team's in the padded observation.
    pub shuffle_slots: bool,
    /// Lessons from specialist bots; their games are started by `lesson` state setters.
    pub lessons: Lessons,
}

impl EnvRules {
    pub fn obs_size(&self) -> usize {
        self.obs
            .layout(self.team_size, self.opponents, self.obs_team_size)
            .with_ball_prediction(self.ball_prediction.len())
            .size
    }

    pub fn cars_per_env(&self) -> usize {
        self.team_size * if self.opponents { 2 } else { 1 }
    }
}

/// What one car did in one finished episode: the practice-task measurements.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EpisodeRecord {
    /// The environment's id, so evaluation can count each environment's episodes in order.
    pub env: u32,
    /// Which state setter started the episode (its index in the settings' list, for the per-setter figures).
    pub setter: u8,
    pub car: u32,
    pub seconds: f32,
    /// Ended by the game or the task (a goal, a touch, a landing) rather than a time limit.
    pub terminal: bool,
    /// Seconds until this car first touched the ball (NaN if it never did).
    pub first_touch: f32,
    /// Seconds until this car was first on its wheels after a step (NaN if never).
    pub landed: f32,
    /// Boost picked up from pads, 0..100 per full tank.
    pub boost_collected: f32,
    /// The ball's distance along the field toward this car's opponents' goal (uu, negative toward its
    /// own) 2 s after the episode's first touch by any car, or when the episode ended if that came
    /// sooner (a goal); NaN if nobody touched the ball.
    pub ball_y_after_touch: f32,
    /// How the episode ended for this car's team: 1 scored, -1 conceded, 0 no goal (a time limit or a
    /// practice-task ending). Self-play ratings count every goal as one game.
    pub goal: i8,
    /// Seconds until any car first touched the ball (NaN if none did); the same in every car's record.
    pub ball_first_touch: f32,
    /// The episode's kickoff, when the kickoff setter started it: `KICKOFF_DIAGONAL`, `KICKOFF_OFF_CENTRE`
    /// or `KICKOFF_BACK`, the most forward spot any car started on (the one nearest the ball; RocketSim
    /// gives both teams the same spots); -1 for another setter. The same in every car's record.
    pub kickoff: i8,
    /// How the episode started, as this car saw it (the weakness map's coarse features).
    pub start: StartState,
}

/// The start of an episode from one car's side: the field turned so this car attacks +y (x turns with it).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StartState {
    pub ball_x: f32,
    pub ball_y: f32,
    pub ball_z: f32,
    pub ball_speed: f32,
    pub car_speed: f32,
    pub car_z: f32,
    /// Cosine of the angle between where the car points and where the ball is, along the floor (1: at it).
    pub facing: f32,
    /// Car to ball (uu).
    pub distance: f32,
}

impl StartState {
    fn of(snap: &GameSnapshot, car: usize) -> Self {
        let state = &snap.cars[car];
        let turn = if state.team == Team::Blue { 1.0 } else { -1.0 };
        let ball = snap.ball.pos;
        let to_ball = ball - state.body.pos;
        let flat = rocketsim::Vec3A::new(to_ball.x, to_ball.y, 0.0).normalize_or_zero();
        let forward = state.body.forward();
        let forward = rocketsim::Vec3A::new(forward.x, forward.y, 0.0).normalize_or_zero();
        Self {
            ball_x: ball.x * turn,
            ball_y: ball.y * turn,
            ball_z: ball.z,
            ball_speed: snap.ball.vel.length(),
            car_speed: state.body.vel.length(),
            car_z: state.body.pos.z,
            facing: forward.dot(flat),
            distance: to_ball.length(),
        }
    }
}

/// The class of the kickoff the cars start from (`EpisodeRecord::kickoff`): the most forward spot taken,
/// each car matched to the nearest spot within `KICKOFF_SPOT_REACH` (kickoff fuzz); -1 if none is on one.
pub fn kickoff_class(cars: &[CarSnapshot]) -> i8 {
    cars.iter()
        .filter_map(|car| {
            let (x, y) = (car.body.pos.x.abs(), car.body.pos.y.abs());
            KICKOFF_SPOTS
                .iter()
                .find(|&&(sx, sy, _)| (x - sx).hypot(y - sy) <= KICKOFF_SPOT_REACH)
                .map(|&(_, _, class)| class)
        })
        .min()
        .unwrap_or(-1)
}

/// One finished lesson game.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LessonRecord {
    pub env: u32,
    pub episode: i64,
    pub lesson: u16,
    /// The stage it started at (0 = closest to the move).
    pub stage: u16,
    /// The learning car.
    pub car: u32,
    pub seconds: f32,
    /// Seconds into the game when the success reward had paid enough; NaN if it never did.
    pub success_seconds: f32,
}

/// The lesson game an environment is playing.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ActiveLesson {
    lesson: usize,
    car: usize,
    stage: usize,
    paid: f32,
    success_seconds: f32,
    /// The other cars are dummy players.
    dummies: bool,
}

/// What environments did since their stats were last taken.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EnvStats {
    pub rewards: RewardStats,
    /// What the counted cars did, summed over their steps (gameplay statistics; idea credited to RLMind).
    pub play: PlayStats,
    pub steps: u64,
    /// Wall time inside `Env::step`, and the part of it spent in the physics engine.
    pub step_time: Duration,
    pub physics_time: Duration,
    /// The part of `step_time` spent predicting the ball, and the predictions made afresh.
    pub prediction_time: Duration,
    pub predictions_fresh: u64,
    pub episodes: Vec<EpisodeRecord>,
    /// Lesson games that ended.
    pub lessons: Vec<LessonRecord>,
    /// With mixed game sizes: `play` per players a side (index = the size); empty otherwise.
    pub play_by_size: Vec<PlayStats>,
}

impl EnvStats {
    pub fn new(reward_terms: usize) -> Self {
        Self {
            rewards: RewardStats::new(reward_terms),
            ..Self::default()
        }
    }

    /// Back to `EnvStats::new(reward_terms)`, keeping the vectors' memory.
    fn reset(&mut self, reward_terms: usize) {
        let Self {
            rewards,
            play,
            steps,
            step_time,
            physics_time,
            prediction_time,
            predictions_fresh,
            episodes,
            lessons,
            play_by_size,
        } = self;
        rewards.reset(reward_terms);
        *play = PlayStats::default();
        *steps = 0;
        *step_time = Duration::ZERO;
        *physics_time = Duration::ZERO;
        *prediction_time = Duration::ZERO;
        *predictions_fresh = 0;
        episodes.clear();
        lessons.clear();
        play_by_size.clear();
    }

    pub fn merge(&mut self, other: &Self) {
        self.rewards.merge(&other.rewards);
        self.play.merge(&other.play);
        self.steps += other.steps;
        self.step_time += other.step_time;
        self.physics_time += other.physics_time;
        self.prediction_time += other.prediction_time;
        self.predictions_fresh += other.predictions_fresh;
        self.episodes.extend_from_slice(&other.episodes);
        self.lessons.extend_from_slice(&other.lessons);
        if self.play_by_size.len() < other.play_by_size.len() {
            self.play_by_size
                .resize(other.play_by_size.len(), PlayStats::default());
        }
        for (mine, theirs) in self.play_by_size.iter_mut().zip(&other.play_by_size) {
            mine.merge(theirs);
        }
    }
}

/// Gameplay statistics: sums over the counted cars' steps, at the end of each step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlayStats {
    pub car_steps: u64,
    /// Steps ending with the car off the ground.
    pub in_air: u64,
    /// Steps in which the car touched the ball.
    pub touches: u64,
    pub demolished: u64,
    pub supersonic: u64,
    /// Sums of the car's speed and of its speed toward the ball (uu/s), and of its boost (0 to 100).
    pub speed: f64,
    pub toward_ball: f64,
    pub boost: f64,
    /// Mechanics (`crate::mechanics`): how many of each, and the steps with the ball on the car.
    pub aerial_touches: u64,
    pub dribbles: u64,
    pub ball_on_car: u64,
    pub flicks: u64,
    pub double_taps: u64,
    pub flip_resets: u64,
    /// Sums over the flip resets of the ball's centre height and its distance from the opponents' goal line (uu).
    pub flip_reset_height: f64,
    pub flip_reset_goal_dist: f64,
    /// Reset musty goals (a goal within 6 s of the car's flip reset, its back flip between), and the sum of
    /// the ball's speed (uu/s) at them.
    pub reset_musty_goals: u64,
    pub reset_musty_goal_speed: f64,
    pub shots: u64,
    pub saves: u64,
    pub demos: u64,
}

impl PlayStats {
    pub fn merge(&mut self, other: &Self) {
        self.car_steps += other.car_steps;
        self.in_air += other.in_air;
        self.touches += other.touches;
        self.demolished += other.demolished;
        self.supersonic += other.supersonic;
        self.speed += other.speed;
        self.toward_ball += other.toward_ball;
        self.boost += other.boost;
        self.aerial_touches += other.aerial_touches;
        self.dribbles += other.dribbles;
        self.ball_on_car += other.ball_on_car;
        self.flicks += other.flicks;
        self.double_taps += other.double_taps;
        self.flip_resets += other.flip_resets;
        self.flip_reset_height += other.flip_reset_height;
        self.flip_reset_goal_dist += other.flip_reset_goal_dist;
        self.reset_musty_goals += other.reset_musty_goals;
        self.reset_musty_goal_speed += other.reset_musty_goal_speed;
        self.shots += other.shots;
        self.saves += other.saves;
        self.demos += other.demos;
    }

    /// Adds the counted cars of a step that ended in `snap`.
    pub fn add(&mut self, snap: &GameSnapshot, events: &StepEvents, counted: &[bool]) {
        for (car, state) in snap.cars.iter().enumerate() {
            if !counted.get(car).copied().unwrap_or(true) {
                continue;
            }
            self.car_steps += 1;
            self.in_air += u64::from(!state.on_ground && !state.is_demoed);
            self.touches += u64::from(events.cars.get(car).is_some_and(|e| e.touched_ball));
            self.demolished += u64::from(state.is_demoed);
            self.supersonic += u64::from(state.is_supersonic);
            self.speed += f64::from(state.body.vel.length());
            let to_ball = (snap.ball.pos - state.body.pos).normalize_or_zero();
            self.toward_ball += f64::from(state.body.vel.dot(to_ball));
            self.boost += f64::from(state.boost);
        }
    }
}

/// The physics of one step, as `Env::step_begin` plans it: `delay` ticks with the controls the cars
/// have, then every car in `drive` takes its new controls, then the other `ticks - delay` ticks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PhysicsInput {
    ticks: u32,
    delay: u32,
    /// One bit per car given an action.
    drive: u8,
    controls: [Controls; MAX_CARS],
}

/// Measurements of the episode in progress.
#[derive(Clone, Debug, Default)]
struct EpisodeTracker {
    first_touch: Vec<Option<u32>>,
    landed: Vec<Option<u32>>,
    boost_collected: Vec<f32>,
    any_touch: Option<u32>,
    ball_y_after_touch: Option<f32>,
    /// `EpisodeRecord::kickoff`.
    kickoff: i8,
    start: Vec<StartState>,
}

impl EpisodeTracker {
    fn restart(&mut self, snap: &GameSnapshot, kickoff: i8) {
        self.kickoff = kickoff;
        let cars = snap.cars.len();
        self.start.clear();
        self.start
            .extend((0..cars).map(|car| StartState::of(snap, car)));
        self.first_touch.clear();
        self.first_touch.resize(cars, None);
        self.landed.clear();
        self.landed.resize(cars, None);
        self.boost_collected.clear();
        self.boost_collected.resize(cars, 0.0);
        self.any_touch = None;
        self.ball_y_after_touch = None;
    }

    fn update(&mut self, ticks: u32, prev: &GameSnapshot, cur: &GameSnapshot, events: &StepEvents) {
        for (car, now) in cur.cars.iter().enumerate() {
            if events.cars[car].touched_ball {
                self.first_touch[car].get_or_insert(ticks);
                self.any_touch.get_or_insert(ticks);
            }
            if now.on_ground {
                self.landed[car].get_or_insert(ticks);
            }
            self.boost_collected[car] += (now.boost - prev.cars[car].boost).max(0.0);
        }
        if let Some(touch) = self.any_touch
            && ticks >= touch + AFTER_TOUCH_TICKS
        {
            self.ball_y_after_touch.get_or_insert(cur.ball.pos.y);
        }
    }

    fn finish(
        &self,
        env: u32,
        setter: u8,
        ticks: u32,
        terminal: bool,
        snap: &GameSnapshot,
        out: &mut Vec<EpisodeRecord>,
    ) {
        let seconds = |t: Option<u32>| t.map_or(f32::NAN, |t| t as f32 / TICK_RATE);
        // An episode that ends within 2 s of the touch (a goal) reports where the ball ended up.
        let ball_y = self
            .any_touch
            .map(|_| self.ball_y_after_touch.unwrap_or(snap.ball.pos.y));
        for (car, state) in snap.cars.iter().enumerate() {
            // Blue attacks +y, so Orange's view of the field is flipped.
            let toward_opponents = if state.team == Team::Blue { 1.0 } else { -1.0 };
            out.push(EpisodeRecord {
                env,
                setter,
                car: car as u32,
                seconds: ticks as f32 / TICK_RATE,
                terminal,
                first_touch: seconds(self.first_touch[car]),
                landed: seconds(self.landed[car]),
                boost_collected: self.boost_collected[car],
                ball_y_after_touch: ball_y.map_or(f32::NAN, |y| y * toward_opponents),
                goal: snap
                    .goal_scored
                    .map_or(0, |scorer| if scorer == state.team { 1 } else { -1 }),
                ball_first_touch: seconds(self.any_touch),
                kickoff: self.kickoff,
                start: self.start.get(car).copied().unwrap_or_default(),
            });
        }
    }
}

/// Per-car output slices of one environment inside the shared buffers.
pub struct AgentRows<'a> {
    pub obs: &'a mut [f32],
    pub mask: &'a mut [u8],
    pub reward: &'a mut [f32],
    pub terminal: &'a mut [u8],
    pub truncated: &'a mut [u8],
    /// Identity of the observation now in `obs`: episode id and step number inside that episode.
    pub episode: &'a mut [i64],
    pub step: &'a mut [i32],
    /// For truncated cars: the last observation before the reset (value bootstrap); untouched otherwise.
    pub final_obs: &'a mut [f32],
    /// Per car: 0, or 1 + the lesson the car is the learning car of; a lesson game's dummy player
    /// -(1 + the lesson), so the trainer leaves its rows out.
    pub lesson: &'a mut [i32],
    /// Per car, for a learning car: the specialist's observation (`Lessons::obs_width` wide, zero-padded)
    /// and its action mask (`Lessons::mask_width`).
    pub lesson_obs: &'a mut [f32],
    pub lesson_mask: &'a mut [u8],
}

pub struct Env {
    rules: Arc<EnvRules>,
    sim: Sim,
    snap: GameSnapshot,
    prev: GameSnapshot,
    events: StepEvents,
    last_actions: Vec<Controls>,
    rewards: RewardSet,
    /// Which cars' rewards enter the statistics (`set_counted`); all of them unless self-play says otherwise.
    counted: Vec<bool>,
    stats: EnvStats,
    clock: EpisodeClock,
    tracker: EpisodeTracker,
    /// Detects mechanics for the gameplay statistics.
    mechanics: Mechanics,
    rng: fastrand::Rng,
    id: u32,
    episodes: u32,
    step_in_episode: i32,
    /// Which state setter started the current episode (its index in the settings' list).
    setter: u8,
    /// Frames for the viewer every few ticks; None while training.
    capture: Option<Capture>,
    /// An outside RLBot bot driving the Orange cars, tick by tick; None for NitroLearn's own games.
    outside: Option<Driver>,
    /// Per car: the scripted benchmark opponent driving it, with what it remembers; None for the policy.
    scripted: Vec<Option<(crate::scripted::Script, crate::scripted::Memory)>>,
    /// The physics of the step in progress (`step_begin`).
    input: PhysicsInput,
    /// With `shuffle_slots`: per car, its place among its team's in the observation this episode;
    /// empty otherwise. Drawn from a generator of its own, so the games play as without it.
    slots: Vec<u8>,
    slot_rng: fastrand::Rng,
    /// The ball's predicted path when anything reads one: its bodies a decision apart now (`path_now`) and
    /// those this observation reads.
    ball_path: Option<BallPath>,
    path_now: Vec<Body>,
    predicted: Vec<Body>,
    /// The team that scored in the last step, which ended the episode; None after any other step.
    last_goal: Option<Team>,
    /// The lesson game being played, if this episode is one.
    lesson: Option<ActiveLesson>,
    /// Per lesson: its own rewards and its success reward.
    lesson_rewards: Vec<(RewardSet, RewardSet)>,
    lesson_paid: Vec<f32>,
    lesson_stats: RewardStats,
    /// Per lesson: its specialist's own endings, if the lesson ends games there.
    lesson_clocks: Vec<Option<EpisodeClock>>,
    /// Per car: a dummy player of the current lesson game, which drives itself and earns nothing.
    silent: Vec<bool>,
    /// Every step as the rewards see it, when a test records them.
    #[cfg(test)]
    record: Option<Vec<RecordedStep>>,
}

impl Env {
    /// Chooses which cars' rewards enter the statistics (one flag per car, in the arena's car order).
    pub fn set_counted(&mut self, counted: &[bool]) -> Result<(), String> {
        if counted.len() != self.counted.len() {
            return Err(format!(
                "expected {} flags (one per car), got {}",
                self.counted.len(),
                counted.len()
            ));
        }
        self.counted.copy_from_slice(counted);
        Ok(())
    }

    /// `id` must be unique within the pool; it prefixes every episode id this environment produces.
    pub fn new(rules: Arc<EnvRules>, id: u32, seed: u64) -> Self {
        let team_size = rules.team_size;
        Self::sized(rules, id, seed, team_size)
    }

    /// An environment of `team_size` a side, whatever `rules.team_size` says (mixed game sizes).
    pub fn sized(rules: Arc<EnvRules>, id: u32, seed: u64, team_size: usize) -> Self {
        let sim = Sim::new(team_size, rules.opponents, seed);
        Self::with_sim(rules, id, seed, sim)
    }

    fn with_sim(rules: Arc<EnvRules>, id: u32, seed: u64, sim: Sim) -> Self {
        let cars = sim.num_cars();
        let ball_path = (rules.prediction_len > 0)
            .then(|| BallPath::for_observation(rules.tick_skip, rules.prediction_len));
        let lesson_rewards = rules
            .lessons
            .lessons
            .iter()
            .map(|lesson| {
                (
                    RewardSet::new(lesson.config.rewards.clone(), rules.tick_skip),
                    RewardSet::new(vec![lesson.config.success.clone()], rules.tick_skip),
                )
            })
            .collect();
        let lesson_clocks = rules
            .lessons
            .lessons
            .iter()
            .map(|lesson| lesson.config.terminals.map(EpisodeClock::new))
            .collect();
        let mut env = Self {
            lesson: None,
            lesson_rewards,
            lesson_paid: vec![0.0; cars],
            // Room for the most terms of any lesson's sets (its own rewards, or its one success reward);
            // what they pay is not logged.
            lesson_stats: RewardStats::new(
                rules
                    .lessons
                    .lessons
                    .iter()
                    .map(|l| l.config.rewards.len().max(1))
                    .max()
                    .unwrap_or(0),
            ),
            lesson_clocks,
            silent: vec![false; cars],
            rewards: RewardSet::new(rules.rewards.clone(), rules.tick_skip),
            counted: vec![true; cars],
            stats: EnvStats::new(rules.rewards.len()),
            clock: EpisodeClock::new(rules.terminals),
            tracker: EpisodeTracker::default(),
            mechanics: Mechanics::new(rules.tick_skip),
            rules,
            sim,
            snap: GameSnapshot::default(),
            prev: GameSnapshot::default(),
            events: StepEvents::default(),
            last_actions: vec![Controls::default(); cars],
            rng: fastrand::Rng::with_seed(seed ^ 0x9E37_79B9_7F4A_7C15),
            id,
            episodes: 0,
            step_in_episode: 0,
            setter: 0,
            capture: None,
            outside: None,
            scripted: vec![None; cars],
            input: PhysicsInput::default(),
            slots: Vec::new(),
            slot_rng: fastrand::Rng::with_seed(seed ^ 0x51_07_5A_17),
            ball_path,
            path_now: Vec::new(),
            predicted: Vec::new(),
            last_goal: None,
            #[cfg(test)]
            record: None,
        };
        env.start_episode();
        env
    }

    /// Hands every car of `team` to a scripted benchmark opponent (`crate::scripted`), or back to the
    /// policy with None: from the next step its controls come from the script and the actions given for
    /// those cars are ignored.
    pub fn set_scripted(&mut self, team: Team, script: Option<crate::scripted::Script>) {
        let mut snap = GameSnapshot::default();
        self.sim.read(&mut snap);
        for (car, slot) in self.scripted.iter_mut().enumerate() {
            if snap.cars[car].team == team {
                *slot = script.map(|s| (s, crate::scripted::Memory::default()));
            }
        }
    }

    fn start_episode(&mut self) {
        for (_, memory) in self.scripted.iter_mut().flatten() {
            *memory = crate::scripted::Memory::default();
        }
        let setter = self
            .rules
            .setters
            .apply(&mut self.sim, &mut self.rng, &mut self.prev);
        self.setter = setter as u8;
        self.lesson = self.rules.setters.kind(setter).lesson().map(|lesson| {
            let config = &self.rules.lessons.lessons[lesson];
            let (car, stage) = config.start(&mut self.sim, &mut self.rng, &mut self.prev);
            let (own, success) = &mut self.lesson_rewards[lesson];
            own.reset();
            success.reset();
            ActiveLesson {
                lesson,
                car,
                stage,
                paid: 0.0,
                success_seconds: f32::NAN,
                dummies: config.config.dummy_players,
            }
        });
        self.silent.fill(false);
        if let Some(active) = self.lesson.filter(|active| active.dummies) {
            self.place_dummies(active.car);
        }
        self.rewards.set_silent(&self.silent);
        for car in 0..self.sim.num_cars() {
            self.sim.set_controls(car, Controls::default());
        }
        self.last_actions.fill(Controls::default());
        self.mechanics.reset();
        self.sim.forget();
        self.sim.details(&mut self.events);
        self.events.prev_details.clone_from(&self.events.details);
        self.events.tick = self.sim.tick();
        self.events.last_touch = None;
        self.rewards.reset();
        self.sim.read(&mut self.snap);
        self.prev.clone_from(&self.snap);
        if let Some(capture) = &mut self.capture {
            capture.restart(&mut self.sim, &self.last_actions);
        }
        self.clock.restart(&self.snap);
        if let Some(clock) = self
            .lesson
            .and_then(|active| self.lesson_clocks[active.lesson].as_mut())
        {
            clock.restart(&self.snap);
        }
        // Read here, after the setter, a lesson's places and the dummy players: where the cars start.
        let kickoff = match self.rules.setters.kind(setter) {
            SetterKind::Kickoff { .. } => kickoff_class(&self.snap.cars),
            _ => -1,
        };
        self.tracker.restart(&self.snap, kickoff);
        self.episodes += 1;
        self.step_in_episode = 0;
        if self.rules.shuffle_slots {
            self.shuffle_slots();
        }
        if let Some(path) = &mut self.ball_path {
            path.forget(); // a new start: predicted afresh, whatever the ball's state
        }
        self.predict_ball();
    }

    /// The ball's predicted bodies for the current state, carried on a decision from the last ones.
    fn predict_ball(&mut self) {
        if let Some(path) = &mut self.ball_path {
            let (start, fresh) = (Instant::now(), path.fresh);
            self.path_now.clear();
            self.path_now
                .extend_from_slice(path.update(self.snap.ball, 1));
            crate::ball_prediction::pick(
                &self.path_now,
                &self.rules.ball_prediction,
                &mut self.predicted,
            );
            self.stats.predictions_fresh += path.fresh - fresh;
            self.stats.prediction_time += start.elapsed();
        }
    }

    /// Gives every car a random place among its team's `obs_team_size` places.
    fn shuffle_slots(&mut self) {
        let room = self.rules.obs_team_size;
        self.slots.resize(self.snap.cars.len(), 0);
        for team in [Team::Blue, Team::Orange] {
            let mut places: Vec<u8> = (0..room as u8).collect();
            self.slot_rng.shuffle(&mut places);
            let cars = self.snap.cars.iter().enumerate();
            for ((car, _), place) in cars.filter(|(_, c)| c.team == team).zip(places) {
                self.slots[car] = place;
            }
        }
    }

    /// Players a side in this arena (mixed game sizes).
    pub fn team_size(&self) -> usize {
        self.sim.num_cars() / if self.rules.opponents { 2 } else { 1 }
    }

    /// A lesson game's dummy players start at their places, facing the ball, some on the move, and are
    /// silent for the rewards.
    fn place_dummies(&mut self, learner: usize) {
        self.sim.read(&mut self.prev);
        for car in 0..self.sim.num_cars() {
            if car == learner || self.drives_outside(car) {
                continue;
            }
            self.silent[car] = true;
            let spot = crate::extras::spot(&self.prev, car, learner);
            let to_ball = self.prev.ball.pos - spot;
            let rot = Mat3A::from_rotation_z(to_ball.y.atan2(to_ball.x));
            let body = Body {
                pos: Vec3A::new(spot.x, spot.y, 17.0),
                rot,
                vel: rot.x_axis * (self.rng.f32() * 900.0),
                ang_vel: Vec3A::ZERO,
            };
            self.sim
                .place_car(car, body, 20.0 + self.rng.f32() * 80.0, true);
        }
    }

    fn episode_id(&self) -> i64 {
        (i64::from(self.id) << 32) | i64::from(self.episodes)
    }

    /// The current state of the game.
    pub fn snapshot(&self) -> &GameSnapshot {
        &self.snap
    }

    /// Appends the state the current observations were built from, as floats, for checks made outside
    /// the core (an imported bot's parity check): the ball (position, rotation columns forward/right/up,
    /// velocity, angular velocity: 18), the team that just scored (-1 none, 0 Blue, 1 Orange), every boost
    /// pad (active 0/1, seconds until active), then per car its team, body (18), boost, the seven flags (on
    /// the ground, jumped, double jumped, flipped, can flip, demolished, supersonic), demolition timer, flip
    /// time left and the controls it last used (8).
    pub fn write_state(&self, out: &mut Vec<f32>) {
        let flag = |on: bool| f32::from(u8::from(on));
        let body = |out: &mut Vec<f32>, b: &crate::snapshot::Body| {
            out.extend(b.pos.to_array());
            for column in [b.rot.x_axis, b.rot.y_axis, b.rot.z_axis] {
                out.extend(column.to_array());
            }
            out.extend(b.vel.to_array());
            out.extend(b.ang_vel.to_array());
        };
        let snap = &self.snap;
        body(out, &snap.ball);
        out.push(
            snap.goal_scored
                .map_or(-1.0, |team| flag(team == crate::snapshot::Team::Orange)),
        );
        for pad in &snap.pads {
            out.extend([flag(pad.active), pad.cooldown]);
        }
        for (car, controls) in snap.cars.iter().zip(&self.last_actions) {
            out.push(flag(car.team == crate::snapshot::Team::Orange));
            body(out, &car.body);
            out.extend([
                car.boost,
                flag(car.on_ground),
                flag(car.has_jumped),
                flag(car.has_double_jumped),
                flag(car.has_flipped),
                flag(car.can_flip),
                flag(car.is_demoed),
                flag(car.is_supersonic),
                car.demo_timer,
                car.flip_time_left,
            ]);
            out.extend(controls.to_floats());
        }
    }

    /// Hands the Orange cars to an outside bot: from the next step it is shown the game before every
    /// physics tick (or every `ticks_per_packet`) and its answers drive them; the actions given for those
    /// cars are ignored. `links`: one program for all of them, or one per car.
    pub fn attach_outside(
        &mut self,
        links: Vec<SharedLink>,
        bot_name: String,
        answer_timeout: Duration,
        start_timeout: Duration,
        ticks_per_packet: u32,
    ) -> Result<(), String> {
        let mut snap = GameSnapshot::default();
        self.sim.read(&mut snap);
        let teams = snap.cars.iter().map(|c| c.team).collect();
        self.outside = Some(Driver::new(
            links,
            teams,
            self.sim.pad_layout(),
            bot_name,
            answer_timeout,
            start_timeout,
            ticks_per_packet,
        )?);
        Ok(())
    }

    /// Whether an outside bot drives `car`.
    pub fn drives_outside(&self, car: usize) -> bool {
        self.outside.as_ref().is_some_and(|o| o.drives(car))
    }

    /// The outside bot's state: why it is gone (None while it plays) and its late ticks so far; None
    /// without an outside bot.
    pub fn outside_status(&self) -> Option<(Option<String>, u64)> {
        self.outside.as_ref().map(|o| (o.gone(), o.late_ticks()))
    }

    /// Starts writing a viewer frame every `every_ticks` ticks (`capture`), beginning with the current state.
    pub fn start_capture(&mut self, every_ticks: u32) {
        self.capture = Some(Capture::new(every_ticks, &mut self.sim, &self.last_actions));
    }

    /// Every car's moment now (`crate::snapshots::record`, as Blue sees it), in car order: what a
    /// `snapshots` start holds, for starts picked from a watched game.
    pub fn moments(&self) -> Vec<[f32; 41]> {
        self.snap
            .cars
            .iter()
            .zip(&self.events.details)
            .map(|(car, detail)| {
                crate::snapshots::to_values(&crate::snapshots::record(car, detail, self.snap.ball))
            })
            .collect()
    }

    /// Keeps each reward term's pay to each car of every step (`RewardSet::keep_parts`), for the viewer.
    pub fn keep_reward_parts(&mut self, on: bool) {
        self.rewards.keep_parts(on);
    }

    /// Each reward term's pay to each car in the last step, `[term * cars + car]` (empty unless kept).
    pub fn reward_parts(&self) -> Vec<f32> {
        self.rewards.parts().to_vec()
    }

    /// The frames written since the last call (empty when capturing is off).
    pub fn take_capture(&mut self) -> Vec<f32> {
        self.capture
            .as_mut()
            .map(|capture| std::mem::take(&mut capture.frames))
            .unwrap_or_default()
    }

    /// Each boost pad's position and whether it is a big one, in the snapshot's order.
    pub fn pad_layout(&self) -> Vec<[f32; 4]> {
        self.sim.pad_layout()
    }

    fn run_ticks(&mut self, ticks: u32) {
        if self.capture.is_none() && self.outside.is_none() {
            self.sim.step(ticks, &mut self.events);
            return;
        }
        for _ in 0..ticks {
            if let Some(outside) = &mut self.outside {
                outside.before_tick(&mut self.sim, &mut self.last_actions);
            }
            self.sim.step(1, &mut self.events);
            if let Some(capture) = &mut self.capture {
                capture.after_tick(&mut self.sim, &self.events, &self.last_actions);
            }
        }
    }

    /// Writes observations, masks and episode identity for the current state.
    pub fn write_observations(&self, rows: &mut AgentRows<'_>) {
        let size = self.rules.obs_size();
        let actions = self.rules.actions.len();
        for car in 0..self.snap.cars.len() {
            self.rules.obs.build_slotted(
                &self.snap,
                car,
                self.last_actions[car],
                self.rules.obs_team_size,
                &self.slots,
                &self.predicted,
                &mut rows.obs[car * size..(car + 1) * size],
            );
            self.rules.actions.write_mask(
                self.rules.masks,
                &self.snap.cars[car],
                &mut rows.mask[car * actions..(car + 1) * actions],
            );
        }
        rows.episode.fill(self.episode_id());
        rows.step.fill(self.step_in_episode);
        rows.lesson.fill(0);
        if let Some(active) = self.lesson {
            let lessons = &self.rules.lessons;
            let (width, masks) = (lessons.obs_width, lessons.mask_width());
            let car = active.car;
            for (row, &silent) in rows.lesson.iter_mut().zip(&self.silent) {
                if silent {
                    *row = -(active.lesson as i32 + 1);
                }
            }
            rows.lesson[car] = active.lesson as i32 + 1;
            lessons.lessons[active.lesson].view(
                &self.snap,
                car,
                self.last_actions[car],
                &self.path_now,
                &self.rules.actions,
                &mut rows.lesson_obs[car * width..(car + 1) * width],
                &mut rows.lesson_mask[car * masks..(car + 1) * masks],
            );
        }
    }

    /// The moment the learning car of a lesson game is in (`crate::snapshots`), with the episode and its
    /// step: for recording a specialist's successful attempts.
    pub fn lesson_moment(&self) -> Option<(i64, i32, [f32; 41])> {
        let car = self.lesson?.car;
        let (state, detail) = (&self.snap.cars[car], &self.events.details[car]);
        let moment = crate::snapshots::record(state, detail, self.snap.ball);
        Some((
            self.episode_id(),
            self.step_in_episode,
            crate::snapshots::to_values(&moment),
        ))
    }

    /// Plays one step with `actions` (indices into the action table, one per car).
    pub fn step(&mut self, actions: &[i32], rows: &mut AgentRows<'_>) {
        self.step_begin(actions);
        self.step_physics();
        self.step_end(rows);
    }

    /// The part of a step before the physics: what happened is cleared, the action delay drawn and
    /// the actions turned into controls.
    fn step_begin(&mut self, actions: &[i32]) {
        let start = Instant::now();
        let rules = &self.rules;
        self.events.clear(self.sim.num_cars());
        self.events.step_seconds = rules.tick_skip as f32 / 120.0;
        if let Some(capture) = &mut self.capture {
            capture.step_started();
        }
        self.input = PhysicsInput {
            ticks: rules.tick_skip,
            delay: rules.action_delay,
            ..PhysicsInput::default()
        };
        for (car, &action) in actions.iter().enumerate() {
            if self.drives_outside(car) {
                continue; // the outside bot's cars keep the controls it set
            }
            self.input.controls[car] = if let Some((script, memory)) = &mut self.scripted[car] {
                crate::scripted::controls(*script, &self.snap, car, memory)
            } else if self.silent[car] {
                // A lesson game's dummy player drives itself; the action chosen for it is not used.
                crate::extras::controls(&self.snap, car, self.lesson.map_or(0, |active| active.car))
            } else {
                rules.actions.controls(action as usize)
            };
            self.input.drive |= 1 << car;
        }
        self.stats.step_time += start.elapsed();
    }

    /// The step's physics as `step_begin` planned it.
    fn step_physics(&mut self) {
        let start = Instant::now();
        let input = self.input;
        if input.delay > 0 {
            self.run_ticks(input.delay);
        }
        self.take_actions();
        self.run_ticks(input.ticks - input.delay);
        self.add_physics_time(start.elapsed());
    }

    /// The cars given an action take it, at tick `delay` of the step: their controls and `last_actions`.
    fn take_actions(&mut self) {
        let input = self.input;
        for (car, &controls) in input.controls.iter().enumerate() {
            if input.drive & (1 << car) != 0 {
                self.sim.set_controls(car, controls);
                self.last_actions[car] = controls;
            }
        }
    }

    /// Time spent on this arena's physics.
    fn add_physics_time(&mut self, spent: Duration) {
        self.stats.physics_time += spent;
        self.stats.step_time += spent;
    }

    /// The part of a step after the physics: the state it reached is read, rewards and endings
    /// written, an ended episode replaced by a new one, and the next observations written.
    fn step_end(&mut self, rows: &mut AgentRows<'_>) {
        let start = Instant::now();
        let ending = self.settle(rows);
        self.conclude(ending, rows);
        self.stats.steps += 1;
        self.stats.step_time += start.elapsed();
    }

    /// Simulates the step and writes rewards and endings; the state is still the one the step reached.
    #[cfg(test)]
    fn advance(&mut self, actions: &[i32], rows: &mut AgentRows<'_>) -> Ending {
        self.step_begin(actions);
        self.step_physics();
        self.settle(rows)
    }

    /// Reads the state the step's physics reached and writes rewards and endings.
    fn settle(&mut self, rows: &mut AgentRows<'_>) -> Ending {
        let rules = &self.rules;
        std::mem::swap(&mut self.prev, &mut self.snap);
        self.sim.read(&mut self.snap);
        std::mem::swap(&mut self.events.details, &mut self.events.prev_details);
        self.sim.details(&mut self.events);
        self.events.tick = self.sim.tick();
        let mut ending =
            self.clock
                .advance(rules.tick_skip, &self.snap, &self.events, &mut self.rng);
        if let Some(active) = self.lesson {
            let max = rules.lessons.lessons[active.lesson].config.max_seconds;
            if ending == Ending::Continues && self.clock.ticks() as f32 / TICK_RATE >= max {
                ending = Ending::Truncated;
            }
            // Where the specialist's own game would have ended, the lesson game is cut short: what the
            // specialist would choose after that is from games it never played.
            if let Some(clock) = self.lesson_clocks[active.lesson].as_mut() {
                let own = clock.advance(rules.tick_skip, &self.snap, &self.events, &mut self.rng);
                if ending == Ending::Continues && own != Ending::Continues {
                    ending = Ending::Truncated;
                }
            }
        }
        self.tracker
            .update(self.clock.ticks(), &self.prev, &self.snap, &self.events);
        // A lesson game's dummy players count for no statistics.
        let counted: std::borrow::Cow<'_, [bool]> = if self.silent.contains(&true) {
            self.counted
                .iter()
                .zip(&self.silent)
                .map(|(&counted, &silent)| counted && !silent)
                .collect()
        } else {
            std::borrow::Cow::Borrowed(&self.counted)
        };
        self.stats.play.add(&self.snap, &self.events, &counted);
        self.mechanics.update(
            &self.prev,
            &self.snap,
            &self.events,
            &counted,
            &mut self.stats.play,
        );
        if let Some(capture) = &mut self.capture {
            capture.mark(self.mechanics.marks());
        }
        if ending != Ending::Continues {
            self.tracker.finish(
                self.id,
                self.setter,
                self.clock.ticks(),
                ending == Ending::Terminal,
                &self.snap,
                &mut self.stats.episodes,
            );
        }
        #[cfg(test)]
        if let Some(record) = &mut self.record {
            record.push((self.prev.clone(), self.snap.clone(), self.events.clone()));
        }
        self.rewards.compute(
            &self.prev,
            &self.snap,
            &self.events,
            &counted,
            rows.reward,
            &mut self.stats.rewards,
        );
        drop(counted);
        let episode = self.episode_id();
        if let Some(active) = &mut self.lesson {
            let car = active.car;
            let (own, success) = &mut self.lesson_rewards[active.lesson];
            own.compute(
                &self.prev,
                &self.snap,
                &self.events,
                &self.counted,
                &mut self.lesson_paid,
                &mut self.lesson_stats,
            );
            rows.reward[car] += self.lesson_paid[car];
            success.compute(
                &self.prev,
                &self.snap,
                &self.events,
                &self.counted,
                &mut self.lesson_paid,
                &mut self.lesson_stats,
            );
            active.paid += self.lesson_paid[car];
            let seconds = self.clock.ticks() as f32 / TICK_RATE;
            if active.success_seconds.is_nan()
                && active.paid >= rules.lessons.lessons[active.lesson].config.min_pay
            {
                active.success_seconds = seconds;
            }
            if ending != Ending::Continues {
                self.stats.lessons.push(LessonRecord {
                    env: self.id,
                    episode,
                    lesson: active.lesson as u16,
                    stage: active.stage as u16,
                    car: car as u32,
                    seconds,
                    success_seconds: active.success_seconds,
                });
            }
        }
        rows.terminal.fill(u8::from(ending == Ending::Terminal));
        rows.truncated.fill(u8::from(ending == Ending::Truncated));
        ending
    }

    /// Saves the final observation of a truncated episode, starts a new episode if one ended, and
    /// writes the observations the next action will be chosen from.
    fn conclude(&mut self, ending: Ending, rows: &mut AgentRows<'_>) {
        self.last_goal = if ending == Ending::Terminal {
            self.snap.goal_scored
        } else {
            None
        };
        if ending != Ending::Terminal {
            self.predict_ball(); // a terminal state is never observed: a new start follows
        }
        match ending {
            Ending::Continues => self.step_in_episode += 1,
            Ending::Truncated => {
                let size = self.rules.obs_size();
                for car in 0..self.snap.cars.len() {
                    self.rules.obs.build_slotted(
                        &self.snap,
                        car,
                        self.last_actions[car],
                        self.rules.obs_team_size,
                        &self.slots,
                        &self.predicted,
                        &mut rows.final_obs[car * size..(car + 1) * size],
                    );
                }
                self.start_episode();
            }
            Ending::Terminal => self.start_episode(),
        }
        self.write_observations(rows);
    }

    /// The simulator, for tests that place the ball or cars.
    #[cfg(test)]
    pub(crate) fn sim_mut(&mut self) -> &mut Sim {
        &mut self.sim
    }

    /// Per car, how the last step ended the episode for its team: 1 its team scored, -1 the other team
    /// scored, 0 no goal (the game goes on, or ended another way).
    pub fn goals_into(&self, out: &mut [i8]) {
        for (sign, car) in out.iter_mut().zip(&self.snap.cars) {
            *sign = self
                .last_goal
                .map_or(0, |scorer| if scorer == car.team { 1 } else { -1 });
        }
    }

    /// Every car's view of the game now as `view` sees it: `obs` holds one row of `view.obs_size()` numbers
    /// per car, `mask` one row of the action table's size; `steps` the view's ball prediction
    /// (`ViewConfig::prediction`).
    pub fn views_into(
        &self,
        view: &crate::views::ViewConfig,
        steps: &[u32],
        obs: &mut [f32],
        mask: &mut [u8],
    ) {
        let cars = self.snap.cars.len();
        let (width, actions) = (obs.len() / cars, mask.len() / cars);
        for car in 0..cars {
            view.write(
                &self.snap,
                car,
                self.last_actions[car],
                steps,
                &self.path_now,
                &self.rules.actions,
                &mut obs[car * width..(car + 1) * width],
                &mut mask[car * actions..(car + 1) * actions],
            );
        }
    }

    /// Statistics since the last call.
    pub fn take_stats(&mut self) -> EnvStats {
        let fresh = self.fresh_stats();
        std::mem::replace(&mut self.stats, fresh)
    }

    /// Adds the statistics since the last call to `total` and starts them again: `take_stats` without
    /// making and freeing a set of vectors per environment each time (the pool's, every iteration).
    pub fn add_stats_to(&mut self, total: &mut EnvStats) {
        total.merge(&self.stats);
        self.stats.reset(self.rules.rewards.len());
    }

    fn fresh_stats(&self) -> EnvStats {
        EnvStats::new(self.rules.rewards.len())
    }
}

/// One recorded step: the state before, the state after and what happened between.
#[cfg(test)]
pub(crate) type RecordedStep = (GameSnapshot, GameSnapshot, StepEvents);

/// `steps` steps of one arena of `config` played with seeded random actions, recorded (for comparing
/// rewards on real game states), and for each step whether it starts an episode.
#[cfg(test)]
pub(crate) fn record_episodes(
    config: &crate::config::PoolConfig,
    steps: usize,
    seed: u64,
) -> (Vec<RecordedStep>, Vec<bool>) {
    use crate::pool::{BufferShape, OwnedBuffers};
    let rules = Arc::new(config.rules().expect("rules"));
    let cars = config.team_size * if config.opponents { 2 } else { 1 };
    let mut owned = OwnedBuffers::new(BufferShape {
        agents: cars,
        obs_size: rules.obs_size(),
        num_actions: rules.actions.len(),
        lesson_obs_size: 0,
        lesson_actions: 0,
    });
    let mut env = Env::new(Arc::clone(&rules), 0, seed);
    env.record = Some(Vec::with_capacity(steps));
    let mut rng = fastrand::Rng::with_seed(seed);
    let mut actions = vec![0; cars];
    let mut ended = Vec::with_capacity(steps);
    for _ in 0..steps {
        actions.fill_with(|| rng.i32(0..crate::actions::NUM_ACTIONS as i32));
        let mut rows = AgentRows {
            obs: &mut owned.obs,
            mask: &mut owned.mask,
            reward: &mut owned.reward,
            terminal: &mut owned.terminal,
            truncated: &mut owned.truncated,
            episode: &mut owned.episode,
            step: &mut owned.step,
            final_obs: &mut owned.final_obs,
            lesson: &mut owned.lesson,
            lesson_obs: &mut owned.lesson_obs,
            lesson_mask: &mut owned.lesson_mask,
        };
        env.step(&actions, &mut rows);
        ended.push(owned.terminal[0] != 0 || owned.truncated[0] != 0);
    }
    let mut starts = vec![true];
    starts.extend(&ended[..ended.len().saturating_sub(1)]);
    (env.record.take().unwrap_or_default(), starts)
}

/// `record_episodes` without where episodes start.
#[cfg(test)]
pub(crate) fn record_random_play(
    config: &crate::config::PoolConfig,
    steps: usize,
    seed: u64,
) -> Vec<RecordedStep> {
    record_episodes(config, steps, seed).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actions::NUM_ACTIONS;

    #[test]
    fn gameplay_statistics_count_only_the_counted_cars() {
        use crate::snapshot::{Body, CarEvents, CarSnapshot};
        use rocketsim::{Mat3A, Vec3A};
        let car = |x: f32, vx: f32, on_ground: bool| CarSnapshot {
            team: Team::Blue,
            body: Body {
                pos: Vec3A::new(x, 0.0, 17.0),
                rot: Mat3A::IDENTITY,
                vel: Vec3A::new(vx, 0.0, 0.0),
                ang_vel: Vec3A::ZERO,
            },
            boost: 40.0,
            on_ground,
            has_jumped: false,
            has_double_jumped: false,
            has_flipped: false,
            can_flip: true,
            is_demoed: false,
            is_supersonic: vx.abs() >= 2200.0,
            demo_timer: 0.0,
            flip_time_left: 0.0,
        };
        let snap = GameSnapshot {
            cars: vec![car(-1000.0, 2300.0, false), car(1000.0, 500.0, true)],
            ball: Body {
                pos: Vec3A::new(0.0, 0.0, 17.0),
                ..Body::RESTING
            },
            ..GameSnapshot::default()
        };
        let mut events = StepEvents::default();
        events.clear(2);
        events.cars[0] = CarEvents {
            touched_ball: true,
            ..CarEvents::default()
        };
        let mut play = PlayStats::default();
        play.add(&snap, &events, &[true, false]);
        assert_eq!(
            (play.car_steps, play.in_air, play.touches, play.supersonic),
            (1, 1, 1, 1)
        );
        assert!(
            (play.toward_ball - 2300.0).abs() < 1e-3,
            "driving straight at the ball"
        );
        play.add(&snap, &events, &[true, true]);
        assert_eq!(play.car_steps, 3);
        assert!(
            (play.toward_ball - (4600.0 - 500.0)).abs() < 1e-2,
            "the second car drives away"
        );
        assert_eq!(play.boost, 120.0);
    }

    use rocketsim::Vec3A;

    use crate::pool::{BufferShape, OwnedBuffers};
    use crate::snapshot::Body;
    use crate::testing::{meshes_loaded, pool_config};

    fn rows(owned: &mut OwnedBuffers) -> AgentRows<'_> {
        AgentRows {
            obs: &mut owned.obs,
            mask: &mut owned.mask,
            reward: &mut owned.reward,
            terminal: &mut owned.terminal,
            truncated: &mut owned.truncated,
            episode: &mut owned.episode,
            step: &mut owned.step,
            final_obs: &mut owned.final_obs,
            lesson: &mut owned.lesson,
            lesson_obs: &mut owned.lesson_obs,
            lesson_mask: &mut owned.lesson_mask,
        }
    }

    /// A step written in one piece, to compare with `Env::step`'s three parts (`step_begin`, `step_physics`
    /// and `step_end`).
    fn step_legacy(env: &mut Env, actions: &[i32], rows: &mut AgentRows<'_>) {
        let start = Instant::now();
        let rules = Arc::clone(&env.rules);
        env.events.clear(env.sim.num_cars());
        env.events.step_seconds = rules.tick_skip as f32 / 120.0;
        if let Some(capture) = &mut env.capture {
            capture.step_started();
        }
        let physics_start = Instant::now();
        let delay = rules.action_delay;
        if delay > 0 {
            env.run_ticks(delay);
        }
        for (car, &action) in actions.iter().enumerate() {
            if env.drives_outside(car) {
                continue;
            }
            let controls = rules.actions.controls(action as usize);
            env.sim.set_controls(car, controls);
            env.last_actions[car] = controls;
        }
        env.run_ticks(rules.tick_skip - delay);
        env.stats.physics_time += physics_start.elapsed();

        let ending = env.settle(rows);
        env.conclude(ending, rows);
        env.stats.steps += 1;
        env.stats.step_time += start.elapsed();
    }

    /// Every buffer's values as bits (so a NaN compares too).
    fn buffer_bits(owned: &OwnedBuffers) -> Vec<u64> {
        let floats = owned
            .obs
            .iter()
            .chain(&owned.reward)
            .chain(&owned.final_obs);
        let floats = floats.map(|v| u64::from(v.to_bits()));
        let bytes = owned
            .mask
            .iter()
            .chain(&owned.terminal)
            .chain(&owned.truncated);
        let bytes = bytes.map(|&v| u64::from(v));
        let ints = owned.episode.iter().map(|&v| v as u64);
        let ints = ints.chain(owned.step.iter().map(|&v| u64::from(v as u32)));
        floats.chain(bytes).chain(ints).collect()
    }

    /// A step in its three parts (before the physics, the physics, after it) gives exactly the step written
    /// in one piece, 2v2 with action delay, with and without a capture (which steps tick by tick).
    #[test]
    fn the_step_in_parts_matches_the_step_in_one_piece() {
        if !meshes_loaded() {
            return;
        }
        let mut config = pool_config(2, 1, 1, 3);
        config.team_size = 2;
        config.action_delay = 2;
        let rules = Arc::new(config.rules().unwrap());
        let shape = BufferShape {
            agents: 4,
            obs_size: rules.obs_size(),
            num_actions: rules.actions.len(),
            lesson_obs_size: 0,
            lesson_actions: 0,
        };
        let mut endings = 0;
        for capture in [false, true] {
            let (mut split, mut old) = (
                Env::new(Arc::clone(&rules), 3, 21),
                Env::new(Arc::clone(&rules), 3, 21),
            );
            if capture {
                split.start_capture(3);
                old.start_capture(3);
            }
            let (mut a, mut b) = (OwnedBuffers::new(shape), OwnedBuffers::new(shape));
            let mut rng = fastrand::Rng::with_seed(4);
            for step in 0..400 {
                let actions: Vec<i32> = (0..4).map(|_| rng.i32(0..NUM_ACTIONS as i32)).collect();
                split.step(&actions, &mut rows(&mut a));
                step_legacy(&mut old, &actions, &mut rows(&mut b));
                assert!(
                    buffer_bits(&a) == buffer_bits(&b),
                    "step {step}, capture {capture}"
                );
                let (frames_a, frames_b) = (split.take_capture(), old.take_capture());
                assert_eq!(frames_a.len(), frames_b.len());
                assert!(
                    frames_a
                        .iter()
                        .zip(&frames_b)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                );
                endings += a
                    .terminal
                    .iter()
                    .chain(&a.truncated)
                    .filter(|&&e| e != 0)
                    .count();
            }
            let (stats_a, stats_b) = (split.take_stats(), old.take_stats());
            assert_eq!(stats_a.rewards, stats_b.rewards);
            assert_eq!(stats_a.steps, stats_b.steps);
            assert!(
                stats_a.physics_time > Duration::ZERO && stats_a.physics_time < stats_a.step_time
            );
        }
        assert!(endings > 20, "only {endings} endings");
    }

    /// With ball prediction on, every observation (final ones of cut-short episodes too) carries the ball's
    /// predicted bodies, close to a fresh prediction from the ball it shows; resets and touches are predicted
    /// afresh, a flying or rolling ball carried on.
    #[test]
    fn ball_prediction_follows_the_game_through_touches_and_resets() {
        use crate::ball_prediction::{BallPath, pick};
        if !meshes_loaded() {
            return;
        }
        let mut config = pool_config(1, 1, 1, 21);
        config.ball_prediction = vec![0.5, 1.0, 2.0];
        config.terminals.max_episode_seconds = 4.0;
        let rules = Arc::new(config.rules().unwrap());
        assert_eq!(rules.ball_prediction, [8, 15, 30]);
        let plain_size = rules.obs.layout(1, true, 0).size;
        assert_eq!(rules.obs_size(), plain_size + 36);
        let mut owned = OwnedBuffers::new(BufferShape {
            agents: 2,
            obs_size: rules.obs_size(),
            num_actions: rules.actions.len(),
            lesson_obs_size: 0,
            lesson_actions: 0,
        });
        let mut env = Env::new(Arc::clone(&rules), 0, 5);
        let mut rng = fastrand::Rng::with_seed(3);
        let size = rules.obs_size();
        let (mut worst, mut cut_short) = (0.0f32, 0);
        let mut expected = vec![0.0; size];
        let mut fresh = Vec::new();
        for _ in 0..600 {
            let actions = [rng.i32(0..90), rng.i32(0..90)];
            let before = env.ball_path.as_ref().unwrap().fresh;
            env.step(&actions, &mut rows(&mut owned));
            // A new episode always predicts afresh.
            if owned.step[0] == 0 {
                assert!(env.ball_path.as_ref().unwrap().fresh > before);
            }
            let path = BallPath::for_observation(8, 30)
                .update(env.snap.ball, 1)
                .to_vec();
            pick(&path, &rules.ball_prediction, &mut fresh);
            for (a, b) in env.predicted.iter().zip(&fresh) {
                worst = worst.max(a.pos.distance(b.pos));
            }
            for car in 0..2 {
                rules.obs.build_predicted(
                    &env.snap,
                    car,
                    env.last_actions[car],
                    0,
                    &env.predicted,
                    &mut expected,
                );
                assert_eq!(owned.obs[car * size..(car + 1) * size], expected[..]);
            }
            if owned.truncated[0] == 1 {
                cut_short += 1;
                // The final observation predicts from the state the episode ended in, so it differs.
                assert_ne!(owned.final_obs[9..45], owned.obs[9..45]);
            }
        }
        let path = env.ball_path.as_ref().unwrap();
        eprintln!(
            "ball prediction under random play: {} of {} decisions predicted afresh; worst gap to a fresh \
             prediction {worst:.2} uu",
            path.fresh, path.updates
        );
        assert!(
            cut_short >= 3,
            "episodes of 4 s in 600 steps (40 s) were cut short"
        );
        assert!(
            path.fresh < path.updates / 2,
            "a flying or rolling ball is carried on"
        );
        assert!(worst < 20.0, "{worst} uu from a fresh prediction");
        // Off, nothing is predicted and the observation is the plain one.
        let plain = Arc::new(pool_config(1, 1, 1, 21).rules().unwrap());
        assert_eq!(plain.obs_size(), plain_size);
        assert!(Env::new(plain, 0, 5).ball_path.is_none());
    }

    /// With an outside bot, Orange's car follows the bot's answers tick by tick and the action
    /// chosen for it is ignored; Blue's car plays as without the bot.
    #[test]
    fn an_outside_bot_drives_the_orange_car_tick_by_tick() {
        use std::sync::Mutex;
        use std::time::Duration;

        use rlbot::flat::{
            ConnectionSettings, ControllerState, CoreMessage, InitComplete, PlayerInput,
        };

        use crate::outside::{LinkState, Listener};
        if !meshes_loaded() {
            return;
        }
        let rules = Arc::new(pool_config(1, 1, 1, 5).rules().unwrap());
        let mut owned = OwnedBuffers::new(BufferShape {
            agents: 2,
            obs_size: rules.obs_size(),
            num_actions: rules.actions.len(),
            lesson_obs_size: 0,
            lesson_actions: 0,
        });
        let drive = (0..NUM_ACTIONS)
            .find(|&i| {
                let c = rules.actions.controls(i);
                c.throttle == 1.0 && c.steer == 0.0 && !c.boost && !c.jump && !c.handbrake
            })
            .unwrap() as i32;
        let listener = Listener::bind().unwrap();
        let port = listener.port();
        let bot = std::thread::spawn(move || {
            let mut c = rlbot::RLBotConnection::new(&format!("127.0.0.1:{port}")).unwrap();
            c.send_packet(ConnectionSettings {
                agent_id: "nitro-outside-0".to_owned(),
                wants_ball_predictions: true,
                wants_comms: false,
                close_between_matches: true,
            })
            .unwrap();
            let info = c.get_starting_info().unwrap();
            let index = info.controllable_team_info.controllables[0].index;
            c.send_packet(InitComplete {}).unwrap();
            let (mut packets, mut predictions) = (0u64, 0u64);
            loop {
                match c.recv_packet() {
                    Ok(CoreMessage::GamePacket(_)) => {
                        packets += 1;
                        let state = ControllerState {
                            throttle: 1.0,
                            steer: -1.0,
                            boost: true,
                            ..Default::default()
                        };
                        c.send_packet(PlayerInput {
                            player_index: index,
                            controller_state: state,
                        })
                        .unwrap();
                    }
                    Ok(CoreMessage::BallPrediction(p)) => {
                        assert_eq!(p.slices.len(), 720);
                        predictions += 1;
                    }
                    Ok(CoreMessage::DisconnectSignal(_)) | Err(_) => {
                        return (index, packets, predictions);
                    }
                    Ok(_) => {}
                }
            }
        });
        let mut pending = listener
            .accept(&["nitro-outside-0".to_owned()], Duration::from_secs(10))
            .unwrap();
        let link = Arc::new(Mutex::new(LinkState::Waiting(
            pending.remove("nitro-outside-0").unwrap(),
        )));
        let (mut plain, mut outside) = (
            Env::new(Arc::clone(&rules), 0, 5),
            Env::new(Arc::clone(&rules), 0, 5),
        );
        outside
            .attach_outside(
                vec![Arc::clone(&link)],
                "Outside".to_owned(),
                Duration::from_secs(2),
                Duration::from_secs(10),
                1,
            )
            .unwrap();
        let steps = 6;
        for step in 0..steps {
            plain.step(&[drive, drive], &mut rows(&mut owned));
            outside.step(&[drive, drive], &mut rows(&mut owned));
            if step == 0 {
                assert_eq!(
                    plain.snap.cars[0].body.pos, outside.snap.cars[0].body.pos,
                    "Blue plays as without the bot"
                );
            }
        }
        let bot_controls = outside.last_actions[1];
        assert!(
            bot_controls.boost && bot_controls.steer == -1.0,
            "the bot's, not the action's"
        );
        let apart = plain.snap.cars[1]
            .body
            .pos
            .distance(outside.snap.cars[1].body.pos);
        assert!(
            apart > 20.0,
            "Orange followed the bot ({apart} uu from the plain game)"
        );
        match &*link.lock().unwrap() {
            LinkState::Playing(bot) => {
                assert_eq!(bot.ticks, steps * u64::from(rules.tick_skip));
                assert_eq!(bot.late_ticks, 0);
            }
            _ => panic!("the bot should be playing"),
        }
        // A rebuilt game (as at every save) on the same link carries on the tick count.
        let mut rebuilt = Env::new(Arc::clone(&rules), 0, 6);
        rebuilt
            .attach_outside(
                vec![Arc::clone(&link)],
                "Outside".to_owned(),
                Duration::from_secs(2),
                Duration::from_secs(10),
                1,
            )
            .unwrap();
        rebuilt.step(&[drive, drive], &mut rows(&mut owned));
        match &mut *link.lock().unwrap() {
            LinkState::Playing(bot) => {
                assert_eq!(bot.ticks, (steps + 1) * u64::from(rules.tick_skip));
                bot.close();
            }
            _ => panic!("the bot should still be playing"),
        }
        let (index, packets, predictions) = bot.join().unwrap();
        assert_eq!(index, 1, "the bot drives Orange's car");
        assert_eq!((packets, predictions), ((steps + 1) * 8, (steps + 1) * 8));
    }

    #[test]
    fn a_capture_writes_a_frame_every_few_ticks_and_leaves_the_game_unchanged() {
        use crate::capture::{CAR, FORMAT, HEAD, PADS_AT, RESTART, SCORE_AT};
        if !meshes_loaded() {
            return;
        }
        let rules = Arc::new(pool_config(2, 1, 1, 5).rules().unwrap());
        let mut owned = OwnedBuffers::new(BufferShape {
            agents: 2,
            obs_size: rules.obs_size(),
            num_actions: rules.actions.len(),
            lesson_obs_size: 0,
            lesson_actions: 0,
        });
        let drive = (0..NUM_ACTIONS)
            .find(|&i| {
                let c = rules.actions.controls(i);
                c.throttle == 1.0 && c.steer == 0.0 && !c.boost && !c.jump && !c.handbrake
            })
            .unwrap() as i32;
        let (mut plain, mut watched) = (
            Env::new(Arc::clone(&rules), 0, 5),
            Env::new(Arc::clone(&rules), 0, 5),
        );
        assert!(plain.take_capture().is_empty(), "off unless started");
        watched.start_capture(2);
        let pads = watched.pad_layout();
        assert_eq!(
            pads.iter().filter(|pad| pad[3] == 1.0).count(),
            6,
            "six big pads"
        );
        let width = HEAD + 2 * CAR;
        let first = watched.take_capture();
        assert_eq!((first.len(), first[0]), (width, RESTART));
        assert_eq!((FORMAT, width), (2, 52 + 2 * 30));
        assert!(
            first[PADS_AT..HEAD].iter().all(|&wait| wait == 0.0),
            "every pad up at a kickoff"
        );
        assert_eq!(first[SCORE_AT..PADS_AT], [0.0, 0.0], "no goals yet");
        assert_eq!(
            (first[7..10].to_vec(), first[10..13].to_vec()),
            (vec![1.0, 0.0, 0.0], vec![0.0, 0.0, 1.0]),
            "the ball rests the right way up"
        );
        for _ in 0..20 {
            plain.step(&[drive, drive], &mut rows(&mut owned));
            watched.step(&[drive, drive], &mut rows(&mut owned));
            let frames = watched.take_capture();
            assert_eq!(frames.len() % width, 0);
            let last = &frames[frames.len() - width..];
            for car in 0..2 {
                let at = HEAD + car * CAR;
                assert_eq!(last[at], car as f32, "Blue, then Orange");
                assert_eq!(last[at + 18], 1.0, "the throttle in use");
                assert_eq!(last[at + 26] as u32 & 15, 15, "four wheels on the floor");
                assert_eq!(
                    last[at + 28..at + 30],
                    [0.0, 0.0],
                    "an Octane body, not demolished"
                );
                assert_eq!(
                    last[at + 1..at + 4],
                    plain.snap.cars[car].body.pos.to_array(),
                    "capturing does not change the game"
                );
            }
        }
    }

    #[test]
    fn the_ball_landing_cut_off_fires_on_the_step_of_the_first_floor_contact() {
        if !meshes_loaded() {
            return;
        }
        let mut config = pool_config(1, 1, 1, 6);
        config.opponents = false;
        config.terminals = TerminalConfig {
            truncate_on_ball_landing: 1.0,
            ..config_terminals()
        };
        let rules = Arc::new(config.rules().unwrap());
        let idle = (0..NUM_ACTIONS)
            .find(|&i| {
                let c = rules.actions.controls(i);
                c.throttle == 0.0
                    && c.steer == 0.0
                    && c.pitch == 0.0
                    && c.yaw == 0.0
                    && c.roll == 0.0
                    && !c.jump
                    && !c.boost
                    && !c.handbrake
            })
            .unwrap() as i32;
        let mut owned = OwnedBuffers::new(BufferShape {
            agents: 1,
            obs_size: rules.obs_size(),
            num_actions: rules.actions.len(),
            lesson_obs_size: 0,
            lesson_actions: 0,
        });
        // Eight drop heights, so the first contact falls on every phase of the 8-tick step.
        for k in 0..8 {
            let height = 400.0 + 75.0 * k as f32;
            let mut env = Env::new(Arc::clone(&rules), 0, 6);
            let ball = Body {
                pos: Vec3A::new(0.0, 2000.0, height),
                ..Body::RESTING
            };
            let far_away = Body {
                pos: Vec3A::new(-3000.0, -3000.0, 17.0),
                ..Body::RESTING
            };
            env.sim.place(ball, &[(far_away, 0.0, true)]);
            env.sim.read(&mut env.snap);
            env.clock.restart(&env.snap);
            let mut ending = Ending::Continues;
            for _ in 0..150 {
                ending = env.advance(&[idle], &mut rows(&mut owned));
                if ending != Ending::Continues {
                    break;
                }
            }
            assert_eq!(ending, Ending::Truncated, "drop from {height}");
            // Free fall of the centre to 100 uu under 650 uu/s²; the ball's drag makes it a little slower.
            // Missing the first bounce would show as hundreds of ticks more (the ball rises again).
            let fall_ticks = (2.0 * (height - 100.0) / 650.0).sqrt() * 120.0;
            let ticks = env.clock.ticks() as f32;
            assert!(
                ticks >= fall_ticks - 8.0 && ticks <= fall_ticks + 24.0,
                "drop from {height}: cut after {ticks} ticks, first contact expected near {fall_ticks:.0}"
            );
        }
    }

    #[test]
    fn truncation_keeps_the_reached_state_for_bootstrapping_and_goals_do_not() {
        if !meshes_loaded() {
            return;
        }
        let config = pool_config(1, 1, 1, 4);
        let rules = Arc::new(config.rules().unwrap());
        let size = rules.obs_size();
        let mut env = Env::new(Arc::clone(&rules), 0, 4);
        let mut owned = OwnedBuffers::new(BufferShape {
            agents: 2,
            obs_size: size,
            num_actions: rules.actions.len(),
            lesson_obs_size: 0,
            lesson_actions: 0,
        });
        let mut rng = fastrand::Rng::with_seed(3);
        let (mut truncations, mut goals) = (0, 0);
        for i in 0..6000 {
            if i % 97 == 0 {
                // Random play rarely scores, so now and then send the ball into the orange net.
                let shot = Body {
                    pos: Vec3A::new(0.0, 4900.0, 300.0),
                    vel: Vec3A::new(0.0, 2500.0, 0.0),
                    ..Body::RESTING
                };
                let cars: Vec<_> = env
                    .snap
                    .cars
                    .iter()
                    .map(|c| (c.body, c.boost, c.on_ground))
                    .collect();
                env.sim.place(shot, &cars);
            }
            let actions = [
                rng.i32(0..NUM_ACTIONS as i32),
                rng.i32(0..NUM_ACTIONS as i32),
            ];
            owned.final_obs.fill(f32::NAN);
            let ending = env.advance(&actions, &mut rows(&mut owned));
            let mut reached = vec![0.0; 2 * size];
            for car in 0..2 {
                rules.obs.build(
                    &env.snap,
                    car,
                    env.last_actions[car],
                    0,
                    &mut reached[car * size..(car + 1) * size],
                );
            }
            let episode_before = env.episode_id();
            env.conclude(ending, &mut rows(&mut owned));
            match ending {
                Ending::Continues => {
                    assert_eq!(owned.obs, reached);
                    assert_eq!(owned.episode, [episode_before; 2]);
                }
                Ending::Truncated => {
                    truncations += 1;
                    assert_eq!(
                        owned.final_obs, reached,
                        "bootstrap must use the state the step reached"
                    );
                    assert_eq!(owned.truncated, [1, 1]);
                    assert_ne!(owned.episode[0], episode_before);
                }
                Ending::Terminal => {
                    goals += 1;
                    assert!(
                        owned.final_obs.iter().all(|v| v.is_nan()),
                        "nothing to bootstrap after a goal"
                    );
                    assert_eq!(owned.terminal, [1, 1]);
                    assert_ne!(owned.episode[0], episode_before);
                }
            }
        }
        assert!(truncations > 10, "only {truncations} truncations");
        assert!(
            goals > 30,
            "only {goals} goals; the terminal branch went untested"
        );
    }

    /// Plays a lone car from `car` (ball at `ball`) with full throttle until the episode ends. The meshes
    /// must be loaded first (`meshes_loaded`).
    fn practice_episode(terminals: TerminalConfig, ball: Body, car: Body) -> EpisodeRecord {
        let mut config = pool_config(1, 1, 1, 5);
        config.opponents = false;
        config.terminals = terminals;
        let rules = Arc::new(config.rules().unwrap());
        let throttle = (0..NUM_ACTIONS)
            .find(|&i| {
                let c = rules.actions.controls(i);
                c.throttle == 1.0 && c.steer == 0.0 && !c.boost && !c.jump && !c.handbrake
            })
            .unwrap() as i32;
        let mut env = Env::new(Arc::clone(&rules), 7, 5);
        let mut owned = OwnedBuffers::new(BufferShape {
            agents: 1,
            obs_size: rules.obs_size(),
            num_actions: rules.actions.len(),
            lesson_obs_size: 0,
            lesson_actions: 0,
        });
        env.sim.place(ball, &[(car, 0.0, false)]);
        for _ in 0..150 {
            if env.advance(&[throttle], &mut rows(&mut owned)) != Ending::Continues {
                return env.take_stats().episodes[0];
            }
        }
        panic!("the episode never ended");
    }

    #[test]
    fn episode_records_measure_landing_and_touching() {
        if !meshes_loaded() {
            return;
        }
        let ball_far = Body {
            pos: Vec3A::new(0.0, 3000.0, 93.0),
            ..Body::RESTING
        };
        let landing = practice_episode(
            TerminalConfig {
                end_on_landing: true,
                ..config_terminals()
            },
            ball_far,
            Body {
                pos: Vec3A::new(1500.0, -1500.0, 80.0),
                ..Body::RESTING
            },
        );
        assert!(landing.terminal && landing.env == 7 && landing.car == 0);
        assert!((0.1..1.0).contains(&landing.landed), "{landing:?}");
        assert!(landing.first_touch.is_nan() && landing.ball_y_after_touch.is_nan());
        assert_eq!(landing.boost_collected, 0.0);

        let touch = practice_episode(
            TerminalConfig {
                end_on_touch: true,
                ..config_terminals()
            },
            Body {
                pos: Vec3A::new(0.0, 300.0, 93.0),
                ..Body::RESTING
            },
            Body {
                pos: Vec3A::new(0.0, 0.0, 17.0),
                rot: rocketsim::Mat3A::from_rotation_z(std::f32::consts::FRAC_PI_2),
                vel: Vec3A::new(0.0, 1500.0, 0.0),
                ang_vel: Vec3A::ZERO,
            },
        );
        assert!(touch.terminal, "{touch:?}");
        assert!((0.0..0.5).contains(&touch.first_touch) && touch.first_touch == touch.seconds);
    }

    #[test]
    fn the_start_state_is_seen_from_each_cars_side() {
        let mut snap = GameSnapshot::default();
        snap.ball.pos = Vec3A::new(500.0, 2000.0, 300.0);
        snap.ball.vel = Vec3A::new(0.0, 300.0, 400.0);
        let car = |team, pos, yaw: f32| CarSnapshot {
            team,
            body: Body {
                pos,
                rot: rocketsim::Mat3A::from_rotation_z(yaw),
                vel: Vec3A::new(0.0, 0.0, 0.0),
                ang_vel: Vec3A::ZERO,
            },
            ..CarSnapshot::default()
        };
        // Blue points along +y at the ball; Orange points along +y away from it.
        snap.cars = vec![
            car(
                Team::Blue,
                Vec3A::new(500.0, 0.0, 17.0),
                std::f32::consts::FRAC_PI_2,
            ),
            car(
                Team::Orange,
                Vec3A::new(500.0, 4000.0, 17.0),
                std::f32::consts::FRAC_PI_2,
            ),
        ];
        let (blue, orange) = (StartState::of(&snap, 0), StartState::of(&snap, 1));
        assert_eq!(
            (blue.ball_x, blue.ball_y, blue.ball_z),
            (500.0, 2000.0, 300.0)
        );
        assert_eq!((orange.ball_x, orange.ball_y), (-500.0, -2000.0));
        assert!((blue.facing - 1.0).abs() < 1e-5 && (orange.facing + 1.0).abs() < 1e-5);
        assert!((blue.distance - Vec3A::new(0.0, 2000.0, 283.0).length()).abs() < 1e-2);
        assert_eq!(
            (blue.ball_speed, blue.car_speed, blue.car_z),
            (500.0, 0.0, 17.0)
        );
    }

    /// The same situation seen from the other side: rotated 180Â° about the vertical axis.
    fn mirrored(body: Body) -> Body {
        let flip = Vec3A::new(-1.0, -1.0, 1.0);
        Body {
            pos: body.pos * flip,
            rot: rocketsim::Mat3A::from_cols(
                body.rot.x_axis * flip,
                body.rot.y_axis * flip,
                body.rot.z_axis * flip,
            ),
            vel: body.vel * flip,
            ang_vel: body.ang_vel * flip,
        }
    }

    fn observe(env: &Env, car: usize) -> Vec<f32> {
        let mut out = vec![0.0; env.rules.obs_size()];
        env.rules
            .obs
            .build(&env.snap, car, env.last_actions[car], 0, &mut out);
        out
    }

    #[test]
    fn a_mirrored_game_gives_each_car_its_counterparts_observations_and_motion() {
        if !meshes_loaded() {
            return;
        }
        let config = pool_config(1, 1, 1, 9);
        let rules = Arc::new(config.rules().unwrap());
        let (mut game, mut mirror) = (
            Env::new(Arc::clone(&rules), 0, 9),
            Env::new(Arc::clone(&rules), 1, 9),
        );
        let ball = Body {
            pos: Vec3A::new(700.0, 400.0, 300.0),
            vel: Vec3A::new(-300.0, 200.0, 100.0),
            ..Body::RESTING
        };
        let blue = Body {
            pos: Vec3A::new(-1200.0, -2000.0, 17.0),
            rot: rocketsim::Mat3A::from_rotation_z(0.9),
            vel: Vec3A::new(500.0, 900.0, 0.0),
            ang_vel: Vec3A::ZERO,
        };
        let orange = Body {
            pos: Vec3A::new(1500.0, 2500.0, 17.0),
            rot: rocketsim::Mat3A::from_rotation_z(-2.0),
            vel: Vec3A::new(-400.0, -800.0, 0.0),
            ang_vel: Vec3A::ZERO,
        };
        // Cars are ordered [blue, orange]; in the mirror each team takes the other's place.
        game.sim
            .place(ball, &[(blue, 40.0, true), (orange, 70.0, true)]);
        mirror.sim.place(
            mirrored(ball),
            &[(mirrored(orange), 70.0, true), (mirrored(blue), 40.0, true)],
        );
        for env in [&mut game, &mut mirror] {
            env.sim.read(&mut env.snap);
        }
        assert_eq!(
            observe(&game, 0),
            observe(&mirror, 1),
            "blue here = orange there"
        );
        assert_eq!(
            observe(&game, 1),
            observe(&mirror, 0),
            "orange here = blue there"
        );

        let mut owned = OwnedBuffers::new(BufferShape {
            agents: 2,
            obs_size: rules.obs_size(),
            num_actions: rules.actions.len(),
            lesson_obs_size: 0,
            lesson_actions: 0,
        });
        let mut rng = fastrand::Rng::with_seed(4);
        // The physics is mirror-symmetric up to float rounding (about 4e-6 after one step), not bit-exact.
        for step in 0..15 {
            let (a, b) = (
                rng.i32(0..NUM_ACTIONS as i32),
                rng.i32(0..NUM_ACTIONS as i32),
            );
            game.advance(&[a, b], &mut rows(&mut owned));
            mirror.advance(&[b, a], &mut rows(&mut owned));
            for (here, there) in [(0, 1), (1, 0)] {
                let (x, y) = (observe(&game, here), observe(&mirror, there));
                let worst = x
                    .iter()
                    .zip(&y)
                    .map(|(p, q)| (p - q).abs())
                    .fold(0.0, f32::max);
                assert!(
                    worst < 1e-4,
                    "step {step}: car {here} differs from its mirror by {worst}"
                );
            }
        }
    }

    fn config_terminals() -> TerminalConfig {
        TerminalConfig {
            no_touch_seconds: 0.0,
            max_episode_seconds: 10.0,
            end_on_touch: false,
            end_on_landing: false,
            truncate_on_ball_landing: 0.0,
        }
    }

    /// Statistics added to a total and started again in place are, take after take, exactly what
    /// `take_stats` gives (rewards, play and episodes, in the same order); the environment's statistics are then
    /// as new, in the same memory.
    #[test]
    fn statistics_taken_in_place_are_those_take_stats_gives() {
        if !meshes_loaded() {
            return;
        }
        let mut config = pool_config(1, 1, 1, 9);
        config.terminals.no_touch_seconds = 1.0;
        let rules = Arc::new(config.rules().unwrap());
        let shape = BufferShape {
            agents: 2,
            obs_size: rules.obs_size(),
            num_actions: rules.actions.len(),
            lesson_obs_size: 0,
            lesson_actions: 0,
        };
        let (mut a, mut b) = (OwnedBuffers::new(shape), OwnedBuffers::new(shape));
        let terms = rules.rewards.len();
        let (mut in_place, mut replaced) =
            (Env::new(Arc::clone(&rules), 0, 3), Env::new(rules, 0, 3));
        let mut rng = fastrand::Rng::with_seed(4);
        // As text, so NaNs (never touched, never succeeded) compare too.
        let text = |stats: &EnvStats| format!("{stats:?}");
        let untimed = |mut stats: EnvStats| {
            (stats.step_time, stats.physics_time) = (Duration::ZERO, Duration::ZERO);
            text(&stats)
        };
        let mut episodes = 0;
        for take in 0..8 {
            for _ in 0..70 {
                let actions: Vec<i32> = (0..2).map(|_| rng.i32(0..NUM_ACTIONS as i32)).collect();
                in_place.step(&actions, &mut rows(&mut a));
                replaced.step(&actions, &mut rows(&mut b));
            }
            // What `take_stats` would hand over: this environment's statistics as they are.
            let mut wanted = EnvStats::new(terms);
            wanted.merge(&in_place.stats.clone());
            let memory = (
                in_place.stats.rewards.raw.as_ptr(),
                in_place.stats.episodes.as_ptr(),
            );
            let mut total = EnvStats::new(terms);
            in_place.add_stats_to(&mut total);
            assert_eq!(text(&total), text(&wanted), "take {take}");
            assert_eq!(
                text(&in_place.stats),
                text(&in_place.fresh_stats()),
                "take {take}"
            );
            assert_eq!(
                (
                    in_place.stats.rewards.raw.as_ptr(),
                    in_place.stats.episodes.as_ptr()
                ),
                memory,
                "take {take}: in place"
            );
            // The same games' statistics the old way, from a twin (their step times differ).
            let mut old = EnvStats::new(terms);
            old.merge(&replaced.take_stats());
            assert_eq!(untimed(total.clone()), untimed(old), "take {take}");
            episodes += total.episodes.len();
        }
        assert!(episodes > 3, "{episodes} episodes");
    }

    fn kickoff_car(x: f32, y: f32, team: Team) -> CarSnapshot {
        CarSnapshot {
            team,
            body: Body {
                pos: Vec3A::new(x, y, 17.0),
                ..Body::RESTING
            },
            ..CarSnapshot::default()
        }
    }

    /// RocketSim's five kickoff spots, Blue's and Orange's (mirrored through the centre), each moved up to
    /// the kickoff setter's largest fuzz (300 uu) in sixteen directions, keep their class.
    #[test]
    fn every_kickoff_spot_is_classed_on_both_teams_through_the_fuzz() {
        use rocketsim::GameMode;
        use rocketsim::consts::car::spawn::get_kickoff_spawn_locations;
        let spots = get_kickoff_spawn_locations(GameMode::Soccar);
        assert_eq!(spots.len(), 5);
        let mut seen = [0; 3];
        for spot in spots {
            let class = match spot.x.abs() {
                2048.0 => KICKOFF_DIAGONAL,
                256.0 => KICKOFF_OFF_CENTRE,
                0.0 => KICKOFF_BACK,
                other => panic!("a kickoff spot at x {other}"),
            };
            seen[class as usize] += 1;
            for team in [Team::Blue, Team::Orange] {
                let side = if team == Team::Blue { 1.0 } else { -1.0 };
                for turn in 0..16 {
                    let angle = turn as f32 * std::f32::consts::TAU / 16.0;
                    for fuzz in [0.0, 150.0, 300.0] {
                        let (x, y) = (
                            side * (spot.x + fuzz * angle.cos()),
                            side * (spot.y + fuzz * angle.sin()),
                        );
                        assert_eq!(
                            kickoff_class(&[kickoff_car(x, y, team)]),
                            class,
                            "{team:?} at ({x}, {y})"
                        );
                    }
                }
            }
        }
        assert_eq!(seen, [2, 2, 1], "two diagonal, two off-centre, one back");
        // 2v2: the most forward spot taken (each team has the same spots).
        let two = [
            kickoff_car(0.0, -4608.0, Team::Blue),
            kickoff_car(-256.0, -3840.0, Team::Blue),
            kickoff_car(0.0, 4608.0, Team::Orange),
            kickoff_car(256.0, 3840.0, Team::Orange),
        ];
        assert_eq!(kickoff_class(&two), KICKOFF_OFF_CENTRE);
        assert_eq!(kickoff_class(&two[..1]), KICKOFF_BACK);
        assert_eq!(
            kickoff_class(&[kickoff_car(1000.0, -1000.0, Team::Blue)]),
            -1
        );
        assert_eq!(
            kickoff_class(&[kickoff_car(1000.0, -3200.0, Team::Blue)]),
            -1,
            "between spots"
        );
        assert_eq!(kickoff_class(&[]), -1);
    }

    /// Real kickoffs in 1v1, 2v2 and 3v3, exact and with the largest fuzz: every start gets the class of
    /// the car nearest the ball (exact) or some class (fuzz), every class that can turns up, and other
    /// setters get none.
    #[test]
    fn kickoff_starts_carry_their_class() {
        if !meshes_loaded() {
            return;
        }
        for team_size in 1..=3 {
            for fuzz_uu in [0.0, 300.0] {
                let mut config = pool_config(1, 1, 1, 11);
                config.team_size = team_size;
                config.state_setters[0].kind = SetterKind::Kickoff { fuzz_uu };
                let rules = Arc::new(config.rules().unwrap());
                let mut env = Env::new(Arc::clone(&rules), 0, 13);
                let mut seen = [0; 3];
                for _ in 0..200 {
                    env.start_episode();
                    let class = env.tracker.kickoff;
                    if !matches!(
                        rules.setters.kind(usize::from(env.setter)),
                        SetterKind::Kickoff { .. }
                    ) {
                        assert_eq!(class, -1);
                        continue;
                    }
                    assert!((0..3).contains(&class), "{team_size}v{team_size}: {class}");
                    seen[class as usize] += 1;
                    if fuzz_uu == 0.0 {
                        let nearest = env
                            .snap
                            .cars
                            .iter()
                            .map(|car| car.body.pos.distance(env.snap.ball.pos))
                            .fold(f32::INFINITY, f32::min);
                        let wanted = [3278.0, 3848.0, 4608.0]
                            .iter()
                            .position(|d| (nearest - d).abs() < 50.0)
                            .unwrap() as i8;
                        assert_eq!(class, wanted, "{team_size}v{team_size}");
                    }
                }
                // With two or three cars a side on distinct spots, one of them is always further forward
                // than the straight-back spot.
                let back = if team_size == 1 {
                    seen[2] > 0
                } else {
                    seen[2] == 0
                };
                assert!(
                    seen[0] > 0 && seen[1] > 0 && back,
                    "{team_size}v{team_size}: {seen:?}"
                );
            }
        }
    }

    /// A finished kickoff episode's records all carry its class and when the ball was first touched by
    /// any car (the earliest of the cars' own first touches).
    #[test]
    fn kickoff_records_carry_the_class_and_the_first_touch_by_any_car() {
        if !meshes_loaded() {
            return;
        }
        let mut config = pool_config(1, 1, 1, 3);
        config.terminals.no_touch_seconds = 6.0;
        config.state_setters[0].kind = SetterKind::Kickoff { fuzz_uu: 300.0 };
        let rules = Arc::new(config.rules().unwrap());
        let boost = (0..NUM_ACTIONS)
            .find(|&i| {
                let c = rules.actions.controls(i);
                c.throttle == 1.0 && c.steer == 0.0 && c.boost && !c.jump && !c.handbrake
            })
            .unwrap() as i32;
        let mut owned = OwnedBuffers::new(BufferShape {
            agents: 2,
            obs_size: rules.obs_size(),
            num_actions: rules.actions.len(),
            lesson_obs_size: 0,
            lesson_actions: 0,
        });
        let mut env = Env::new(Arc::clone(&rules), 0, 5);
        let mut records = Vec::new();
        for _ in 0..8000 {
            env.step(&[boost, boost], &mut rows(&mut owned));
            records.extend(env.take_stats().episodes);
        }
        let (mut kickoffs, mut touched) = (0, 0);
        for episode in records.chunks(2) {
            assert_eq!((episode[0].car, episode[1].car), (0, 1));
            assert_eq!(episode[0].kickoff, episode[1].kickoff);
            let first = episode[0].first_touch.min(episode[1].first_touch);
            for record in episode {
                assert!(
                    record.ball_first_touch == first
                        || (record.ball_first_touch.is_nan() && first.is_nan()),
                    "{episode:?}"
                );
            }
            if episode[0].setter == 0 {
                assert!((0..3).contains(&episode[0].kickoff), "{episode:?}");
                kickoffs += 1;
                touched += usize::from(!first.is_nan());
            } else {
                assert_eq!(episode[0].kickoff, -1);
            }
        }
        assert!(
            kickoffs > 10 && touched > 2,
            "{kickoffs} kickoffs, {touched} touched"
        );
    }

    /// Every game here is a lesson game: one Blue car is the learning car, with the specialist's own
    /// view (a lone car's native observation, which is its own observation without the opponent) and mask;
    /// the lesson's reward is paid to it alone; the game ends at the lesson's time limit and is recorded.
    #[test]
    fn a_lesson_game_gives_one_blue_car_the_specialists_view_and_ends_at_its_time_limit() {
        use crate::setters::{SetterKind, WeightedSetter};
        if !meshes_loaded() {
            return;
        }
        let mut config = pool_config(1, 1, 1, 9);
        config.rewards.clear();
        config.lessons = vec![
            serde_json::from_value(serde_json::json!({
                "name": "lone", "observation": "native", "team_size": 1, "opponents": false,
                "action_masks": "standard",
                "rewards": [{"kind": {"name": "air"}, "weight": 2.0, "zero_sum": null},
                            {"kind": {"name": "face_ball"}, "weight": 0.5, "zero_sum": null}],
                "success": {"kind": {"name": "touch_ball"}, "weight": 1.0, "zero_sum": null},
                "min_pay": 0.5, "max_seconds": 1.0,
                "stages": [{"setters": [{"kind": {"name": "ball_touch", "min_distance_uu": 300.0,
                                                  "max_distance_uu": 500.0}, "weight": 1.0}]}]
            }))
            .unwrap(),
        ];
        config.state_setters = vec![WeightedSetter {
            kind: SetterKind::Lesson { lesson: 0 },
            weight: 1.0,
        }];
        let rules = Arc::new(config.rules().unwrap());
        let width = rules.lessons.obs_width;
        assert!(
            width > 0 && width < rules.obs_size(),
            "a lone car sees less than a 1v1 car"
        );
        let mut owned = OwnedBuffers::new(BufferShape {
            agents: 2,
            obs_size: rules.obs_size(),
            num_actions: rules.actions.len(),
            lesson_obs_size: width,
            lesson_actions: rules.lessons.mask_width(),
        });
        let mut env = Env::new(Arc::clone(&rules), 0, 5);
        env.write_observations(&mut rows(&mut owned));
        assert_eq!(
            owned.lesson,
            [1, 0],
            "Blue's car (the only Blue car) learns"
        );
        assert!(owned.lesson_obs[..width].iter().any(|&x| x != 0.0));
        assert!(
            owned.lesson_obs[width..].iter().all(|&x| x == 0.0),
            "the other car has no view"
        );
        assert!(
            owned.lesson_mask[..rules.actions.len()]
                .iter()
                .any(|&m| m != 0)
        );
        let (view, me) = crate::lessons::view_of(&env.snap, 0, 1, false);
        let mut own = vec![0.0; width];
        rules.obs.build(&view, me, env.last_actions[0], 0, &mut own);
        assert_eq!(
            own,
            owned.lesson_obs[..width],
            "the specialist's view, as its own game would show it"
        );
        let mut steps = 0;
        loop {
            steps += 1;
            let ending = env.advance(&[0, 0], &mut rows(&mut owned));
            if ending == Ending::Continues {
                assert_eq!(
                    owned.reward[1], 0.0,
                    "the lesson's reward is the learning car's alone"
                );
                continue;
            }
            assert_eq!(
                ending,
                Ending::Truncated,
                "ended by the lesson's time limit"
            );
            break;
        }
        assert_eq!(
            steps,
            (TICK_RATE / rules.tick_skip as f32).ceil() as usize,
            "1 s of decisions"
        );
        let record = env.take_stats().lessons;
        assert_eq!(record.len(), 1);
        assert_eq!(
            (record[0].lesson, record[0].stage, record[0].car),
            (0, 0, 0)
        );
        assert!((record[0].seconds - 1.0).abs() < 0.01);
    }

    /// With dummy players, a 2v2 lesson game's other three cars drive themselves (not the actions
    /// given), start at their places, earn nothing (zero-sum included), are marked for the trainer to leave
    /// out, and keep off the ball while the learning car plays it.
    #[test]
    fn a_lesson_games_dummy_players_drive_themselves_earn_nothing_and_keep_off_the_ball() {
        use crate::setters::{SetterKind, WeightedSetter};
        if !meshes_loaded() {
            return;
        }
        let mut config = pool_config(1, 1, 1, 4);
        config.team_size = 2;
        config.rewards = serde_json::from_value(serde_json::json!([
            {"kind": {"name": "touch_ball"}, "weight": 1.0,
             "zero_sum": {"team_spirit": 0.5, "opponent_scale": 1.0}},
            {"kind": {"name": "pickup_boost"}, "weight": 1.0, "zero_sum": null}
        ]))
        .unwrap();
        config.lessons = vec![
            serde_json::from_value(serde_json::json!({
                "name": "lone", "observation": "native", "team_size": 1, "opponents": false,
                "action_masks": "standard", "rewards": [],
                "success": {"kind": {"name": "touch_ball"}, "weight": 1.0, "zero_sum": null},
                "min_pay": 0.5, "max_seconds": 4.0, "dummy_players": true,
                "stages": [{"setters": [{"kind": {"name": "ball_touch", "min_distance_uu": 300.0,
                                                  "max_distance_uu": 900.0}, "weight": 1.0}]}]
            }))
            .unwrap(),
        ];
        config.state_setters = vec![WeightedSetter {
            kind: SetterKind::Lesson { lesson: 0 },
            weight: 1.0,
        }];
        let rules = Arc::new(config.rules().unwrap());
        let mut owned = OwnedBuffers::new(BufferShape {
            agents: 4,
            obs_size: rules.obs_size(),
            num_actions: rules.actions.len(),
            lesson_obs_size: rules.lessons.obs_width,
            lesson_actions: rules.lessons.mask_width(),
        });
        let mut env = Env::new(Arc::clone(&rules), 0, 6);
        env.write_observations(&mut rows(&mut owned));
        // Every car is given the action that drives the learning car at the ball (full throttle, the
        // nearest steer), so the ball is played hard around the dummies, which ignore it.
        let chase = |snap: &GameSnapshot, car: usize| {
            let body = &snap.cars[car].body;
            let local = body.rot.transpose() * (snap.ball.pos - body.pos);
            let steer = (local.y.atan2(local.x) * 2.5).clamp(-1.0, 1.0);
            (0..rules.actions.len())
                .filter(|&a| {
                    let c = rules.actions.controls(a);
                    c.throttle == 1.0 && !c.jump && !c.handbrake
                })
                .min_by(|&a, &b| {
                    let d = |a: usize| (rules.actions.controls(a).steer - steer).abs();
                    d(a).total_cmp(&d(b))
                })
                .unwrap() as i32
        };
        let (mut games, mut steps, mut dummy_touches, mut learner_touches) = (0, 0, 0, 0);
        let mut ignored = false;
        while games < 40 {
            let learner = env.lesson.unwrap().car;
            let action = chase(&env.snap, learner);
            let dummies: Vec<usize> = (0..4).filter(|&c| c != learner).collect();
            for &d in &dummies {
                assert_eq!(owned.lesson[d], -1, "a dummy's rows are marked");
                let spot = crate::extras::spot(&env.snap, d, learner);
                if env.step_in_episode == 0 {
                    assert!(env.snap.cars[d].body.pos.distance(env.snap.ball.pos) > 1000.0);
                    assert!(
                        spot.distance(Vec3A::new(
                            env.snap.cars[d].body.pos.x,
                            env.snap.cars[d].body.pos.y,
                            0.0
                        )) < 600.0,
                        "starts near its place"
                    );
                }
            }
            assert_eq!(owned.lesson[learner], 1);
            let ending = env.advance(&[action; 4], &mut rows(&mut owned));
            steps += 1;
            for &d in &dummies {
                assert_eq!(owned.reward[d], 0.0, "a dummy earns nothing");
                dummy_touches += usize::from(env.events.cars[d].touched_ball);
                ignored |= env.last_actions[d] != rules.actions.controls(action as usize);
            }
            learner_touches += usize::from(env.events.cars[learner].touched_ball);
            if ending != Ending::Continues {
                games += 1;
            }
            env.conclude(ending, &mut rows(&mut owned));
        }
        assert!(ignored, "the dummies drive themselves");
        assert!(
            learner_touches > 80,
            "the learning car plays the ball ({learner_touches} touches)"
        );
        assert_eq!(
            dummy_touches, 0,
            "no dummy touched the ball in {games} games, {steps} steps"
        );
    }

    /// With the specialist's own endings, a lesson game is cut short (truncated) where the specialist's
    /// game would have ended (here: at its first touch of the ball), though the bot's own game goes on.
    #[test]
    fn a_lesson_game_is_cut_short_where_the_specialists_own_game_would_end() {
        use crate::setters::{SetterKind, WeightedSetter};
        if !meshes_loaded() {
            return;
        }
        let mut config = pool_config(1, 1, 1, 2);
        config.terminals.no_touch_seconds = 0.0;
        config.lessons = vec![
            serde_json::from_value(serde_json::json!({
                "name": "lone", "observation": "native", "team_size": 1, "opponents": false,
                "action_masks": "standard", "rewards": [],
                "success": {"kind": {"name": "touch_ball"}, "weight": 1.0, "zero_sum": null},
                "min_pay": 0.5, "max_seconds": 4.0, "dummy_players": true,
                "terminals": {"no_touch_seconds": 0.0, "max_episode_seconds": 0.0, "end_on_touch": true,
                              "end_on_landing": false},
                "stages": [{"setters": [{"kind": {"name": "ball_touch", "min_distance_uu": 300.0,
                                                  "max_distance_uu": 900.0}, "weight": 1.0}]}]
            }))
            .unwrap(),
        ];
        config.state_setters = vec![WeightedSetter {
            kind: SetterKind::Lesson { lesson: 0 },
            weight: 1.0,
        }];
        let rules = Arc::new(config.rules().unwrap());
        assert!(
            !rules.terminals.end_on_touch,
            "the bot's own game goes on after a touch"
        );
        let mut owned = OwnedBuffers::new(BufferShape {
            agents: 2,
            obs_size: rules.obs_size(),
            num_actions: rules.actions.len(),
            lesson_obs_size: rules.lessons.obs_width,
            lesson_actions: rules.lessons.mask_width(),
        });
        let mut env = Env::new(Arc::clone(&rules), 0, 6);
        env.write_observations(&mut rows(&mut owned));
        let chase = |snap: &GameSnapshot, car: usize| {
            let body = &snap.cars[car].body;
            let local = body.rot.transpose() * (snap.ball.pos - body.pos);
            let steer = (local.y.atan2(local.x) * 2.5).clamp(-1.0, 1.0);
            (0..rules.actions.len())
                .filter(|&a| {
                    let c = rules.actions.controls(a);
                    c.throttle == 1.0 && !c.jump && !c.handbrake
                })
                .min_by(|&a, &b| {
                    let d = |a: usize| (rules.actions.controls(a).steer - steer).abs();
                    d(a).total_cmp(&d(b))
                })
                .unwrap() as i32
        };
        let (mut touched_games, mut games) = (0, 0);
        while games < 20 {
            let learner = env.lesson.unwrap().car;
            let action = chase(&env.snap, learner);
            let ending = env.advance(&[action; 2], &mut rows(&mut owned));
            let touched = env.events.cars[learner].touched_ball;
            if env.snap.goal_scored.is_none() {
                assert_eq!(
                    ending != Ending::Continues,
                    touched || env.clock.ticks() as f32 / TICK_RATE >= 4.0,
                    "ends at the specialist's touch or the time limit"
                );
                if touched {
                    assert_eq!(ending, Ending::Truncated, "cut short, not the game's end");
                }
            }
            if ending != Ending::Continues {
                games += 1;
                touched_games += usize::from(touched);
            }
            env.conclude(ending, &mut rows(&mut owned));
        }
        assert!(
            touched_games > 10,
            "{touched_games} of {games} games ended at a touch"
        );
    }
}
