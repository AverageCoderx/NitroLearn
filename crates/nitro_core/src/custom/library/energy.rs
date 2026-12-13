//! A car's "energy": its height, speed, boost and available jump and flip, as a share of a car at the ceiling
//! at top speed (EnergyReward, in GigaLearn's CommonRewards.h and community GigaLearn bots; CREDITS.md).
//! Changed: nothing by default. With `improvement_share` part of the pay is for raising the energy, and the
//! level is taken over the true maximum, so the reward stays within 0 to 1.

use crate::custom::prelude::*;

const GRAVITY: f64 = 650.0;
const MASS: f64 = 180.0;

/// Every step: the car's energy over that of a car at the ceiling at top speed, about 0 to 1.06 (height
/// counted at three quarters, boost at 797,000 a unit, a jump while it has one, a flip while it has one in
/// the air). 0 while demolished. With `improvement_share` s above 0: (1 - s) x the energy over its true
/// maximum (0 to 1) plus s x how fast it rose this step (0 to 1, full at `improvement_full`), so 0 to 1.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Energy {
    /// The share of the pay for raising the energy (0 = the original reward; 0.5 = half for the level,
    /// half for the rise). Losing energy pays nothing from this share; neither does a step that starts or
    /// ends demolished (respawning refills boost and the flip).
    #[serde(default)]
    pub improvement_share: f32,
    /// The rise that pays the improvement share in full, as a share of the true maximum per second (0.5 =
    /// half the full range in a second); a slower rise pays in proportion.
    #[serde(default = "improvement_full")]
    pub improvement_full: f32,
}

fn improvement_full() -> f32 {
    0.5
}

/// The original reward's scale: a car at the ceiling at top speed.
const MAX: f64 = MASS * GRAVITY * (CEILING_Z as f64 - 17.0)
    + 0.5 * MASS * (CAR_MAX_SPEED as f64) * (CAR_MAX_SPEED as f64);
/// The most the sum below can reach: height at three quarters, top speed, a full tank, a jump and a flip.
const TRUE_MAX: f64 = MASS * GRAVITY * (CEILING_Z as f64 - 17.0) * 0.75
    + 0.5 * MASS * (CAR_MAX_SPEED as f64) * (CAR_MAX_SPEED as f64)
    + 7.97e5 * 100.0
    + 0.35 * MASS * (292.0 * 292.0 + 550.0 * 550.0);

fn energy(me: &CarSnapshot) -> f64 {
    let speed = f64::from(me.body.vel.length());
    let mut energy = 0.0;
    if me.can_flip {
        energy += 0.35 * MASS * (292.0 * 292.0);
    }
    if me.can_flip && !me.on_ground {
        energy += 0.35 * MASS * 550.0 * 550.0;
    }
    energy += MASS * GRAVITY * (f64::from(me.body.pos.z) - 17.0) * 0.75;
    energy += 0.5 * MASS * speed * speed;
    energy += 7.97e5 * f64::from(me.boost);
    energy
}

impl Reward for Energy {
    fn every_step(&self) -> bool {
        true
    }

    fn value(
        &self,
        prev: &GameSnapshot,
        cur: &GameSnapshot,
        events: &StepEvents,
        car: usize,
    ) -> f32 {
        let me = &cur.cars[car];
        if me.is_demoed {
            return 0.0;
        }
        let share = f64::from(self.improvement_share.clamp(0.0, 1.0));
        if share == 0.0 {
            return (energy(me) / MAX) as f32;
        }
        let level = (energy(me) / TRUE_MAX).clamp(0.0, 1.0);
        let before = prev.cars.get(car).filter(|c| !c.is_demoed);
        let rise = match before {
            Some(was) if events.step_seconds > 0.0 && self.improvement_full > 0.0 => {
                let per_second =
                    (energy(me) - energy(was)) / TRUE_MAX / f64::from(events.step_seconds);
                (per_second / f64::from(self.improvement_full)).clamp(0.0, 1.0)
            }
            _ => 0.0,
        };
        ((1.0 - share) * level + share * rise) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet};

    const MAX: f64 = 713_259_000.0;

    #[test]
    fn counts_height_speed_boost_jump_and_flip() {
        let r: Energy = serde_json::from_value(serde_json::json!({})).unwrap();
        let mut g = game(
            Vec3A::new(0.0, 0.0, 93.15),
            &[
                (Team::Blue, Vec3A::new(0.0, -1000.0, 17.0)),
                (Team::Orange, Vec3A::new(0.0, 1000.0, 17.0)),
            ],
        );
        let events = quiet(2);
        let resting = (0.35 * 180.0 * 292.0 * 292.0 + 7.97e5 * 33.0) / MAX;
        assert!((f64::from(r.value(&g, &g, &events, 0)) - resting).abs() < 1e-6);
        assert_eq!(
            r.value(&g, &g, &events, 0),
            r.value(&g, &g, &events, 1),
            "the same for Orange"
        );
        let me = &mut g.cars[0];
        me.on_ground = false;
        me.body.pos.z = 1017.0;
        me.body.vel = Vec3A::new(0.0, 1000.0, 0.0);
        let flying = (0.35 * 180.0 * (292.0f64 * 292.0 + 550.0 * 550.0)
            + 180.0 * 650.0 * 1000.0 * 0.75
            + 0.5 * 180.0 * 1e6
            + 7.97e5 * 33.0)
            / MAX;
        assert!((f64::from(r.value(&g, &g, &events, 0)) - flying).abs() < 1e-6);
        g.cars[0].can_flip = false;
        g.cars[0].boost = 0.0;
        let spent = (180.0 * 650.0 * 1000.0 * 0.75 + 0.5 * 180.0 * 1e6) / MAX;
        assert!((f64::from(r.value(&g, &g, &events, 0)) - spent).abs() < 1e-6);
        g.cars[0].is_demoed = true;
        assert_eq!(r.value(&g, &g, &events, 0), 0.0);
    }

    #[test]
    fn half_for_the_level_and_half_for_the_rise_stays_between_0_and_1() {
        let r: Energy =
            serde_json::from_value(serde_json::json!({"improvement_share": 0.5})).unwrap();
        assert!(
            (TRUE_MAX / MAX - 1.0629).abs() < 1e-3,
            "the original peaks near 1.06"
        );
        let prev = game(
            Vec3A::new(0.0, 0.0, 93.15),
            &[
                (Team::Blue, Vec3A::new(0.0, -1000.0, 17.0)),
                (Team::Orange, Vec3A::new(0.0, 1000.0, 17.0)),
            ],
        );
        let mut events = quiet(2);
        events.step_seconds = 4.0 / 120.0;
        // No change: only the level, halved, over the true maximum.
        let still = r.value(&prev, &prev, &events, 0);
        assert!((f64::from(still) - 0.5 * energy(&prev.cars[0]) / TRUE_MAX).abs() < 1e-6);
        // Speeding up by 50 uu/s in a step: the rise in a second over improvement_full, at most 1.
        let mut cur = prev.clone();
        cur.cars[0].body.vel = Vec3A::new(0.0, 1500.0, 0.0);
        let mut faster = prev.clone();
        faster.cars[0].body.vel = Vec3A::new(0.0, 1450.0, 0.0);
        let gained =
            (energy(&cur.cars[0]) - energy(&faster.cars[0])) / TRUE_MAX / (4.0 / 120.0) / 0.5;
        let want = 0.5 * energy(&cur.cars[0]) / TRUE_MAX + 0.5 * gained.min(1.0);
        assert!((f64::from(r.value(&faster, &cur, &events, 0)) - want).abs() < 1e-6);
        // Slowing down pays the level only; nothing goes past 1 or below 0, even from rest to the ceiling.
        assert!(
            (f64::from(r.value(&cur, &faster, &events, 0))
                - 0.5 * energy(&faster.cars[0]) / TRUE_MAX)
                .abs()
                < 1e-6
        );
        let mut top = prev.clone();
        top.cars[0].on_ground = false;
        top.cars[0].body.pos.z = CEILING_Z;
        top.cars[0].body.vel = Vec3A::new(0.0, CAR_MAX_SPEED, 0.0);
        top.cars[0].boost = 100.0;
        let peak = r.value(&prev, &top, &events, 0);
        assert!(peak <= 1.0 && peak > 0.9, "{peak}");
        // A respawn pays no rise: the step began demolished.
        let mut dead = prev.clone();
        dead.cars[0].is_demoed = true;
        assert!((f64::from(r.value(&dead, &prev, &events, 0)) - still as f64).abs() < 1e-6);
        // The default is the original reward, unchanged.
        let plain: Energy = serde_json::from_value(serde_json::json!({})).unwrap();
        assert!(
            (f64::from(plain.value(&prev, &cur, &events, 0)) - energy(&cur.cars[0]) / MAX).abs()
                < 1e-6
        );
    }
}
