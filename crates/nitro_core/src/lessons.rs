//! Lessons from specialist bots: a share of games starts from a specialist's starts,
//! given to one learning car, and in those games the trainer pulls that car's choices toward the
//! specialist's. The core's part: the lesson's stages (from the closest start to the move to the furthest),
//! starting a lesson game at the current stage, the specialist's own view of the game (its observation and
//! action mask, built from the state with its settings), the lesson's own rewards for the learning car,
//! whether the move was done (its success reward paid enough), and the game's time limit.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::Deserialize;

use crate::actions::{ActionTable, MaskRule};
use crate::obs::ObsKind;
use crate::rewards::RewardTerm;
use crate::setters::{SetterMix, WeightedSetter};
use crate::sim::Sim;
use crate::snapshot::{Controls, GameSnapshot, Team};
use crate::snapshots::{self, Area, Snapshot};
use crate::terminals::TerminalConfig;

/// One stage as the settings describe it.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, untagged)]
pub enum StageConfig {
    /// Built-in starts (as `[[state_setters]]`); the lesson goes to the Blue car nearest the ball.
    Setters { setters: Vec<WeightedSetter> },
    /// Recorded moments from a snapshot CSV (`crate::snapshots`), optionally only those `seconds_to_success`
    /// from `within` (an attempt file), moved within `area` ([x0, x1, y0, y1]) and nudged.
    Snapshots {
        snapshots: String,
        #[serde(default)]
        area: Option<[f32; 4]>,
        #[serde(default)]
        nudge: f32,
        #[serde(default)]
        within: Option<[f32; 2]>,
    },
}

/// A lesson as the settings describe it (built by the Python side from a specialist package).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LessonConfig {
    pub name: String,
    /// The specialist's observation, its padding and its game's size.
    pub observation: ObsKind,
    #[serde(default)]
    pub obs_team_size: usize,
    pub team_size: usize,
    pub opponents: bool,
    pub action_masks: MaskRule,
    /// Paid to the learning car in lesson games, on top of the bot's own rewards (weights already include
    /// the lesson's reward weight).
    #[serde(default)]
    pub rewards: Vec<RewardTerm>,
    /// The move was done once this reward (weight 1) has paid `min_pay` to the learning car.
    pub success: RewardTerm,
    pub min_pay: f32,
    /// Lesson games end (cut short) after this long.
    pub max_seconds: f32,
    pub stages: Vec<StageConfig>,
    /// The specialist's ball prediction: its times in seconds and the tick skip it decided at (0 = this
    /// bot's, the only one a ball prediction can be read at). None by default.
    #[serde(default)]
    pub ball_prediction: Vec<f32>,
    #[serde(default)]
    pub tick_skip: u32,
    /// The other cars of a lesson game are dummy players (`crate::extras`): they drive to places players
    /// take around the play and keep clear of it, earn nothing and are not learned from.
    #[serde(default)]
    pub dummy_players: bool,
    /// The specialist's own game endings: a lesson game is cut short (truncated, so the bot's value carries
    /// on) once the specialist's own game would have ended. None: only at `max_seconds`.
    #[serde(default)]
    pub terminals: Option<TerminalConfig>,
    /// The stage the first games start at (the trainer's coach moves it later; 0 = closest to the move).
    #[serde(default)]
    pub stage: usize,
    /// The factor on the lesson's share of games at the start (below 1 once it graduated).
    #[serde(default = "one")]
    pub share_scale: f32,
}

fn one() -> f32 {
    1.0
}

impl LessonConfig {
    pub fn problem(&self) -> Option<String> {
        if self.stages.is_empty() {
            return Some(format!("lesson '{}' has no stages", self.name));
        }
        if !(self.max_seconds > 0.0 && self.max_seconds.is_finite()) {
            return Some(format!(
                "lesson '{}': max_seconds must be above 0",
                self.name
            ));
        }
        if !(self.share_scale >= 0.0 && self.share_scale.is_finite()) {
            return Some(format!(
                "lesson '{}': share_scale must be 0 or more",
                self.name
            ));
        }
        if !self.min_pay.is_finite() {
            return Some(format!("lesson '{}': min_pay must be a number", self.name));
        }
        if self.team_size == 0 || self.team_size > 4 {
            return Some(format!("lesson '{}': team_size must be 1 to 4", self.name));
        }
        self.rewards
            .iter()
            .chain([&self.success])
            .find_map(RewardTerm::problem)
            .map(|p| format!("lesson '{}': {p}", self.name))
    }
}

enum Stage {
    Setters(SetterMix),
    Snapshots {
        moments: Vec<Snapshot>,
        area: Option<Area>,
        nudge: f32,
    },
}

/// A lesson ready to play: its stages loaded, the current stage set by the trainer.
pub struct Lesson {
    pub config: LessonConfig,
    stages: Vec<Stage>,
    stage: AtomicUsize,
    /// Size of the specialist's observation.
    pub obs_size: usize,
    /// The decisions of this bot's games its ball prediction reads (empty = none).
    pub prediction: Vec<u32>,
}

impl Lesson {
    /// Loads the stages (snapshot files are read here); `team_size`/`opponents`/`tick_skip` are the learning
    /// bot's game.
    pub fn new(
        config: LessonConfig,
        team_size: usize,
        opponents: bool,
        tick_skip: u32,
    ) -> Result<Self, String> {
        if let Some(problem) = config.problem() {
            return Err(problem);
        }
        let name = config.name.clone();
        if config.team_size > team_size || (config.opponents && !opponents) {
            return Err(format!(
                "lesson '{name}': the specialist played {} a side{}; this bot's games are too small for its view",
                config.team_size,
                if config.opponents {
                    " with opponents"
                } else {
                    ""
                }
            ));
        }
        let prediction = if config.ball_prediction.is_empty() {
            Vec::new()
        } else if !config.observation.pads() {
            return Err(format!(
                "lesson '{name}': ball prediction needs the native or nitro_v2 observation"
            ));
        } else if config.tick_skip != 0 && config.tick_skip != tick_skip {
            return Err(format!(
                "lesson '{name}': the specialist reads a ball prediction at tick skip {}, this bot plays at \
                 {tick_skip}; a ball prediction is read only at the bot's own tick skip",
                config.tick_skip
            ));
        } else {
            crate::ball_prediction::decisions(&config.ball_prediction, tick_skip)
                .map_err(|err| format!("lesson '{name}': {err}"))?
        };
        let obs_size = config
            .observation
            .checked_layout(config.team_size, config.opponents, config.obs_team_size)
            .map_err(|err| format!("lesson '{name}': {err}"))?
            .with_ball_prediction(prediction.len())
            .size;
        let mut stages = Vec::with_capacity(config.stages.len());
        for (number, stage) in config.stages.iter().enumerate() {
            let at = |err: String| format!("lesson '{name}', stage {}: {err}", number + 1);
            stages.push(match stage {
                StageConfig::Setters { setters } => {
                    if setters.iter().any(|s| s.kind.is_lesson()) {
                        return Err(at("a stage cannot start another lesson".to_owned()));
                    }
                    if let Some(problem) = setters.iter().find_map(WeightedSetter::problem) {
                        return Err(at(problem.to_owned()));
                    }
                    if setters.iter().map(|s| s.weight).sum::<f32>() <= 0.0 {
                        return Err(at("needs a start with a weight above 0".to_owned()));
                    }
                    Stage::Setters(
                        SetterMix::new(setters.clone(), team_size, opponents).map_err(at)?,
                    )
                }
                StageConfig::Snapshots {
                    snapshots: file,
                    area,
                    nudge,
                    within,
                } => {
                    let text = std::fs::read_to_string(file)
                        .map_err(|err| at(format!("reading {file}: {err}")))?;
                    let rows =
                        snapshots::parse_csv(&text).map_err(|err| at(format!("{file}: {err}")))?;
                    for (n, row) in rows.iter().enumerate() {
                        if let Some(problem) = snapshots::problem(&row.snapshot) {
                            return Err(at(format!("{file}, moment {}: {problem}", n + 1)));
                        }
                    }
                    let moments: Vec<Snapshot> = rows
                        .into_iter()
                        .filter(|row| match (within, row.seconds_to_success) {
                            (None, _) => true,
                            (Some([lo, hi]), Some(s)) => s >= *lo && s < *hi,
                            (Some(_), None) => false,
                        })
                        .map(|row| row.snapshot)
                        .collect();
                    if moments.is_empty() {
                        return Err(at(format!("{file} has no moments for this stage")));
                    }
                    Stage::Snapshots {
                        moments,
                        area: area.map(|[x0, x1, y0, y1]| Area {
                            x: (x0, x1),
                            y: (y0, y1),
                        }),
                        nudge: *nudge,
                    }
                }
            });
        }
        let first = config.stage.min(stages.len() - 1);
        Ok(Self {
            config,
            stages,
            stage: AtomicUsize::new(first),
            obs_size,
            prediction,
        })
    }

    pub fn stages(&self) -> usize {
        self.stages.len()
    }

    /// The stage new lesson games start at (0 = closest to the move).
    pub fn stage(&self) -> usize {
        self.stage.load(Ordering::Relaxed)
    }

    pub fn set_stage(&self, stage: usize) {
        self.stage
            .store(stage.min(self.stages.len() - 1), Ordering::Relaxed);
    }

    /// Starts a lesson game at the current stage; returns the learning car and the stage.
    pub fn start(
        &self,
        sim: &mut Sim,
        rng: &mut fastrand::Rng,
        scratch: &mut GameSnapshot,
    ) -> (usize, usize) {
        let stage = self.stage();
        match &self.stages[stage] {
            Stage::Setters(mix) => {
                mix.apply(sim, rng, scratch);
                sim.read(scratch);
                (nearest_blue(scratch), stage)
            }
            Stage::Snapshots {
                moments,
                area,
                nudge,
            } => {
                let moment =
                    snapshots::moved(&moments[rng.usize(..moments.len())], rng, *area, *nudge);
                let car = snapshots::random_blue_car(sim, rng);
                snapshots::place(sim, rng, &moment, car);
                (car, stage)
            }
        }
    }

    /// The specialist's observation of the game for car `me` (its view: `me`, then its teammates and
    /// opponents nearest the ball, as many as its own games had) and its action mask.
    #[allow(clippy::too_many_arguments)]
    pub fn view(
        &self,
        snap: &GameSnapshot,
        me: usize,
        prev_action: Controls,
        path: &[crate::snapshot::Body],
        actions: &ActionTable,
        obs_out: &mut [f32],
        mask_out: &mut [u8],
    ) {
        let (view, me_in_view) = view_of(snap, me, self.config.team_size, self.config.opponents);
        let mut predicted = Vec::new();
        if !self.prediction.is_empty() {
            crate::ball_prediction::pick(path, &self.prediction, &mut predicted);
        }
        self.config.observation.build_predicted(
            &view,
            me_in_view,
            prev_action,
            self.config.obs_team_size,
            &predicted,
            &mut obs_out[..self.obs_size],
        );
        obs_out[self.obs_size..].fill(0.0);
        actions.write_mask(self.config.action_masks, &snap.cars[me], mask_out);
    }
}

/// The Blue car nearest the ball (car 0 if there is none).
fn nearest_blue(snap: &GameSnapshot) -> usize {
    (0..snap.cars.len())
        .filter(|&c| snap.cars[c].team == Team::Blue)
        .min_by(|&a, &b| {
            let d = |c: usize| snap.cars[c].body.pos.distance(snap.ball.pos);
            d(a).total_cmp(&d(b))
        })
        .unwrap_or(0)
}

/// The game as a specialist that played `team_size` a side (with or without opponents) sees it from car
/// `me`: `me`, its nearest-to-the-ball teammates and opponents, in the game's car order; and where `me` is
/// in it.
pub fn view_of(
    snap: &GameSnapshot,
    me: usize,
    team_size: usize,
    opponents: bool,
) -> (GameSnapshot, usize) {
    let team = snap.cars[me].team;
    let by_nearness = |same: bool| {
        let mut cars: Vec<usize> = (0..snap.cars.len())
            .filter(|&c| c != me && (snap.cars[c].team == team) == same)
            .collect();
        cars.sort_by(|&a, &b| {
            let d = |c: usize| snap.cars[c].body.pos.distance(snap.ball.pos);
            d(a).total_cmp(&d(b))
        });
        cars
    };
    let mut keep = vec![me];
    keep.extend(by_nearness(true).into_iter().take(team_size - 1));
    if opponents {
        keep.extend(by_nearness(false).into_iter().take(team_size));
    }
    keep.sort_unstable();
    let mut view = snap.clone();
    view.cars = keep.iter().map(|&c| snap.cars[c]).collect();
    let at = keep.iter().position(|&c| c == me).expect("me is kept");
    (view, at)
}

/// Every lesson of a pool, shared by its environments.
pub struct Lessons {
    pub lessons: Vec<Arc<Lesson>>,
    /// Widest specialist observation (the lesson observation buffer's row width).
    pub obs_width: usize,
    /// Size of the action table the specialists chose from (this bot's: they must share it).
    actions: usize,
}

impl Lessons {
    pub fn new(
        configs: Vec<LessonConfig>,
        team_size: usize,
        opponents: bool,
        tick_skip: u32,
        actions: usize,
    ) -> Result<Self, String> {
        let lessons = configs
            .into_iter()
            .map(|c| Lesson::new(c, team_size, opponents, tick_skip).map(Arc::new))
            .collect::<Result<Vec<_>, _>>()?;
        let obs_width = lessons.iter().map(|l| l.obs_size).max().unwrap_or(0);
        Ok(Self {
            lessons,
            obs_width,
            actions,
        })
    }

    pub fn is_empty(&self) -> bool {
        self.lessons.is_empty()
    }

    /// Mask columns of the lesson buffers: the action table's size with any lesson, none without.
    pub fn mask_width(&self) -> usize {
        if self.is_empty() { 0 } else { self.actions }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::{Body, CarSnapshot};
    use rocketsim::Vec3A;

    fn car(team: Team, x: f32) -> CarSnapshot {
        CarSnapshot {
            team,
            body: Body {
                pos: Vec3A::new(x, 0.0, 17.0),
                ..Body::RESTING
            },
            ..CarSnapshot::default()
        }
    }

    #[test]
    fn a_specialists_view_keeps_the_car_and_its_nearest_teammates_and_opponents() {
        let mut snap = GameSnapshot::default();
        snap.ball.pos = Vec3A::new(0.0, 0.0, 93.0);
        snap.cars = vec![
            car(Team::Blue, 100.0),
            car(Team::Orange, 3000.0),
            car(Team::Blue, 2000.0),
            car(Team::Orange, 500.0),
        ];
        let (solo, at) = view_of(&snap, 2, 1, false);
        assert_eq!((solo.cars.len(), at), (1, 0));
        assert_eq!(solo.cars[0].body.pos.x, 2000.0);
        let (duel, at) = view_of(&snap, 0, 1, true);
        assert_eq!(at, 0);
        let xs: Vec<f32> = duel.cars.iter().map(|c| c.body.pos.x).collect();
        assert_eq!(
            xs,
            [100.0, 500.0],
            "the nearer opponent, in the game's order"
        );
        let (all, at) = view_of(&snap, 2, 2, true);
        assert_eq!((all.cars.len(), at), (4, 2));
    }

    #[test]
    fn bad_lessons_are_refused_with_a_reason() {
        let json = serde_json::json!({
            "name": "x", "observation": "native", "team_size": 2, "opponents": true,
            "action_masks": "standard", "success": {"kind": {"name": "touch_ball"}, "weight": 1.0, "zero_sum": null},
            "min_pay": 1.0, "max_seconds": 6.0,
            "stages": [{"setters": [{"kind": {"name": "kickoff", "fuzz_uu": 0.0}, "weight": 1.0}]}]
        });
        let config: LessonConfig = serde_json::from_value(json.clone()).unwrap();
        let err = Lesson::new(config.clone(), 1, true, 8).err().unwrap();
        assert!(err.contains("too small"), "{err}");
        assert!(Lesson::new(config, 2, true, 8).is_ok());
        let mut empty: LessonConfig = serde_json::from_value(json.clone()).unwrap();
        empty.stages.clear();
        assert!(
            Lesson::new(empty, 2, true, 8)
                .err()
                .unwrap()
                .contains("no stages")
        );
        let mut far: LessonConfig = serde_json::from_value(json).unwrap();
        far.stage = 5;
        assert_eq!(
            Lesson::new(far, 2, true, 8).unwrap().stage(),
            0,
            "within the stages there are"
        );
    }

    /// After a rebuild of the games (every save), lessons start at the coach's stage and share, not at
    /// stage 1 and full share.
    #[test]
    fn a_rebuilt_pool_starts_lessons_at_their_stage_and_share() {
        use crate::setters::{SetterKind, WeightedSetter};
        let mut config = crate::testing::pool_config(2, 1, 1, 0);
        let setter = |kind| serde_json::json!({"setters": [{"kind": kind, "weight": 1.0}]});
        config.lessons = vec![
            serde_json::from_value(serde_json::json!({
                "name": "x", "observation": "native", "team_size": 1, "opponents": false,
                "action_masks": "standard",
                "success": {"kind": {"name": "touch_ball"}, "weight": 1.0, "zero_sum": null},
                "min_pay": 1.0, "max_seconds": 6.0, "stage": 1, "share_scale": 0.25,
                "stages": [setter(serde_json::json!({"name": "kickoff", "fuzz_uu": 0.0})),
                           setter(serde_json::json!({"name": "boost_pickup"}))]
            }))
            .unwrap(),
        ];
        config.state_setters.push(WeightedSetter {
            kind: SetterKind::Lesson { lesson: 0 },
            weight: 2.0,
        });
        let rules = config.rules().unwrap();
        assert_eq!(rules.lessons.lessons[0].stage(), 1);
        assert_eq!(rules.setters.weight(2), 0.5, "2 x 0.25");
        assert_eq!(
            rules.setters.weight(0),
            1.0,
            "the others as the settings say"
        );
    }

    #[test]
    fn a_stage_file_with_a_moment_the_game_could_not_be_in_is_refused() {
        // A car at rest on its wheels facing +Y, the ball ahead; then the same car far off the field.
        let mut v = [0.0f32; 41];
        (v[1], v[2], v[9], v[13], v[17], v[18], v[31], v[34]) =
            (-1000.0, 17.0, 1.0, 1.0, 1.0, 1.0, 50.0, 93.15);
        let fine = snapshots::from_values(&v);
        let mut far = fine;
        far.car.pos.x = 1e20;
        let line = |s: &Snapshot| snapshots::to_values(s).map(|v| v.to_string()).join(",");
        let file =
            std::env::temp_dir().join(format!("nitro_lesson_moments_{}.csv", std::process::id()));
        let text = format!(
            "{}\n{}\n{}\n",
            snapshots::COLUMNS.join(","),
            line(&fine),
            line(&far)
        );
        std::fs::write(&file, text).unwrap();
        let config: LessonConfig = serde_json::from_value(serde_json::json!({
            "name": "x", "observation": "native", "team_size": 1, "opponents": false,
            "action_masks": "standard",
            "success": {"kind": {"name": "touch_ball"}, "weight": 1.0, "zero_sum": null},
            "min_pay": 1.0, "max_seconds": 6.0,
            "stages": [{"snapshots": file.to_string_lossy()}]
        }))
        .unwrap();
        let made = Lesson::new(config, 1, false, 8);
        std::fs::remove_file(&file).ok();
        let err = made.err().expect("refused");
        assert!(
            err.contains("moment 2") && err.contains("off the field"),
            "{err}"
        );
    }
}
