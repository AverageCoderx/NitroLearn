//! A penalty for bumping a teammate, from a community tournament bot's rewards (TeammateBumpPenaltyReward),
//! whose author let it be used. Only the bumping car pays: the one whose bump cooldown started again.

use crate::custom::prelude::*;

/// −1 on a step this car bumps a teammate (being bumped by one costs nothing). 0 otherwise.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TeammateBumpPenalty {
    // no settings
}

impl Reward for TeammateBumpPenalty {
    fn value(
        &self,
        _prev: &GameSnapshot,
        _cur: &GameSnapshot,
        events: &StepEvents,
        car: usize,
    ) -> f32 {
        // A bump restarts the bumper's cooldown, which cannot otherwise rise.
        let bumped = events.detail(car).bump_cooldown > events.prev_detail(car).bump_cooldown;
        if events.cars[car].bumped_teammate && bumped {
            -1.0
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom::kit::testing::{game, quiet};

    #[test]
    fn the_bumper_of_a_teammate_pays_for_either_team() {
        let r: TeammateBumpPenalty = serde_json::from_value(serde_json::json!({})).unwrap();
        let g = game(
            Vec3A::ZERO,
            &[
                (Team::Blue, Vec3A::new(0.0, -1000.0, 17.0)),
                (Team::Blue, Vec3A::new(0.0, -800.0, 17.0)),
                (Team::Orange, Vec3A::new(0.0, 1000.0, 17.0)),
                (Team::Orange, Vec3A::new(0.0, 800.0, 17.0)),
            ],
        );
        let mut events = quiet(4);
        for (bumper, victim) in [(0, 1), (2, 3)] {
            events.cars[bumper].bumped_teammate = true;
            events.cars[victim].bumped_teammate = true;
            events.details[bumper].bump_cooldown = 0.2;
            events.details[bumper].last_contact_car = Some(victim);
            events.details[victim].last_contact_car = Some(bumper);
        }
        assert_eq!(r.value(&g, &g, &events, 0), -1.0);
        assert_eq!(r.value(&g, &g, &events, 2), -1.0, "Orange the same");
        assert_eq!(r.value(&g, &g, &events, 1), 0.0, "the bumped one");
        // The next step: the cooldown counts down, no new bump.
        let mut later = quiet(4);
        later.prev_details = events.details.clone();
        later.details = events.details.clone();
        later.details[0].bump_cooldown = 0.13;
        assert_eq!(r.value(&g, &g, &later, 0), 0.0);
        // An opponent bumped: no penalty.
        let mut opponent = quiet(4);
        opponent.cars[0].bumped_opponent = true;
        opponent.details[0].bump_cooldown = 0.2;
        assert_eq!(r.value(&g, &g, &opponent, 0), 0.0);
    }
}
