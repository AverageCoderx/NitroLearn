# ruff: noqa
import math

import numpy as np
from helpers import KPH_TO_VEL, distance, own_goal_of
from rlgym_sim.utils import common_values
from rlgym_sim.utils.common_values import BALL_MAX_SPEED, BLUE_TEAM, CAR_MAX_SPEED, CEILING_Z, ORANGE_TEAM
from rlgym_sim.utils.gamestates import GameState, PlayerData
from rlgym_sim.utils.reward_functions import RewardFunction


class SpeedTowardBallReward(RewardFunction):
    """The guide's favourite: only speed towards the ball, never away from it."""

    def reset(self, initial_state: GameState):
        pass

    def get_reward(self, player: PlayerData, state: GameState, previous_action) -> float:
        player_vel = player.car_data.linear_velocity
        pos_diff = state.ball.position - player.car_data.position
        dist_to_ball = np.linalg.norm(pos_diff)
        dir_to_ball = pos_diff / dist_to_ball
        speed_toward_ball = np.dot(player_vel, dir_to_ball)
        if speed_toward_ball > 0:
            return speed_toward_ball / CAR_MAX_SPEED
        else:
            return 0


class InAirReward(RewardFunction):
    def reset(self, initial_state):
        pass

    def get_reward(self, player, state, previous_action):
        return 1 if not player.on_ground else 0


class HardHitReward(RewardFunction):
    """Pays a touch by how much it changed the ball's speed."""

    MIN = 20 * KPH_TO_VEL
    MAX = 130 * KPH_TO_VEL

    def __init__(self):
        super().__init__()
        self.last_ball_vel = np.zeros(3)

    def reset(self, initial_state):
        self.last_ball_vel = initial_state.ball.linear_velocity

    def get_reward(self, player, state, previous_action):
        reward = 0
        if player.ball_touched:
            change = distance(state.ball.linear_velocity, self.last_ball_vel)
            if change >= self.MIN:
                reward = min(1.0, change / self.MAX)
        return reward


class TouchAgainReward(RewardFunction):
    """Less for every touch in a row without landing; memory for each player."""

    def __init__(self, decay=0.5):
        self.decay = decay
        self.streak = {}

    def reset(self, initial_state):
        self.streak.clear()

    def get_reward(self, player, state, previous_action):
        worth = self.streak.get(player.car_id, 1.0)
        if player.on_ground:
            worth = min(1.0, worth + 0.1)
        reward = 0.0
        if player.ball_touched:
            reward = worth * max(0, state.ball.position[2] - 150) / CEILING_Z
            worth = max(0.1, worth * self.decay)
        self.streak[player.car_id] = worth
        return reward


class ClosestReward(RewardFunction):
    def reset(self, initial_state):
        pass

    def get_reward(self, player, state, previous_action):
        mine = distance(player.car_data.position, state.ball.position)
        for other in state.players:
            if other.car_id == player.car_id:
                continue
            if (
                other.team_num == player.team_num
                and distance(other.car_data.position, state.ball.position) < mine
            ):
                return 0
        return 1


class SpacingReward(RewardFunction):
    """Teammates should stay apart, opponents are counted when near."""

    def reset(self, initial_state):
        pass

    def get_reward(self, player, state, previous_action):
        penalty = 0
        near = 0
        for p in state.players:
            if p is player:
                continue
            gap = np.linalg.norm(p.car_data.position - player.car_data.position)
            if p.team_num == player.team_num:
                if gap < 1500:
                    penalty += 1 - gap / 1500
            elif gap < 2500 and not p.is_demoed:
                near += 1
        return -penalty + 0.1 * near


class NearestOpponentReward(RewardFunction):
    def reset(self, initial_state):
        pass

    def get_reward(self, player, state, previous_action):
        dists = [
            np.linalg.norm(p.car_data.position - state.ball.position)
            for p in state.players
            if p.team_num != player.team_num
        ]
        best = np.inf
        for p in state.players:
            if p.team_num == player.team_num:
                d = np.linalg.norm(p.car_data.position - state.ball.position)
                if d < best:
                    best = d
        return float(np.tanh((min(dists) - best) / 2000)) + 0.01 * len(dists)


class DefendReward(RewardFunction):
    """Between the ball and the own goal, seen from Blue's side for both teams."""

    def reset(self, initial_state):
        pass

    def get_reward(self, player, state, previous_action):
        if player.team_num == ORANGE_TEAM:
            car, ball = player.inverted_car_data, state.inverted_ball
        else:
            car, ball = player.car_data, state.ball
        behind = car.position[1] < ball.position[1]
        to_goal = own_goal_of(player) - player.car_data.position
        facing = np.dot(player.car_data.forward(), to_goal / np.linalg.norm(to_goal))
        away = abs(car.position[0]) / common_values.SIDE_WALL_X
        return (1 if behind else -1) * (1 - away) + 0.25 * np.clip(facing, 0, 1) ** 2


class BoostUseReward(RewardFunction):
    def __init__(self, waste=0.5):
        self.waste = waste
        self.last_boost = None

    def reset(self, initial_state):
        self.last_boost = {p.car_id: p.boost_amount for p in initial_state.players}

    def get_reward(self, player, state, previous_action):
        before = self.last_boost[player.car_id]
        self.last_boost[player.car_id] = player.boost_amount
        change = player.boost_amount - before
        fast = np.linalg.norm(player.car_data.linear_velocity) > 2200
        if change < 0 and fast:
            return change * self.waste
        return math.sqrt(player.boost_amount) - math.sqrt(before) if change > 0 else 0


class AirTimeTouchReward(RewardFunction):
    """Counts the steps in the air and pays them out at the touch."""

    def __init__(self, tick_skip=8):
        self.seconds = tick_skip / 120
        self.steps = {}

    def reset(self, initial_state):
        self.steps = {}

    def get_reward(self, player, state, previous_action):
        key = player.car_id
        if key not in self.steps or player.on_ground:
            self.steps[key] = 0
        else:
            self.steps[key] += 1
        if player.ball_touched:
            return min(self.steps[key] * self.seconds, 1.75) / 1.75
        return 0


class LastTouchReward(RewardFunction):
    def reset(self, initial_state):
        self.first = True

    def get_reward(self, player, state, previous_action):
        toward = state.ball.linear_velocity[1] * (1 if player.team_num == BLUE_TEAM else -1)
        return toward / BALL_MAX_SPEED if state.last_touch == player.car_id else 0.0


class ZeroSumTouch(HardHitReward):
    """Built on another reward."""

    def get_reward(self, player, state, previous_action):
        got = super().get_reward(player, state, previous_action)
        return got * 2 if got > 0.5 else got
