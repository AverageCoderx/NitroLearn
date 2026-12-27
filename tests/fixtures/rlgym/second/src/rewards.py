# ruff: noqa
# Written for NitroLearn's tests: rewards as people write them for RLGym 2.
from typing import Any, Dict, List

import numpy as np
from rlgym.api import AgentID, RewardFunction
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import Car, GameState


class SpeedTowardBallReward(RewardFunction[AgentID, GameState, float]):
    """The one from RLGym's own quick start, kind for kind."""

    def reset(self, agents: List[AgentID], initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        pass

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info) -> Dict[AgentID, float]:
        rewards = {}
        for agent in agents:
            car = state.cars[agent]
            car_physics = car.physics if car.is_orange else car.inverted_physics
            ball_physics = state.ball if car.is_orange else state.inverted_ball
            player_vel = car_physics.linear_velocity
            pos_diff = ball_physics.position - car_physics.position
            dist_to_ball = np.linalg.norm(pos_diff)
            dir_to_ball = pos_diff / dist_to_ball
            speed_toward_ball = np.dot(player_vel, dir_to_ball)
            rewards[agent] = max(speed_toward_ball / common_values.CAR_MAX_SPEED, 0.0)
        return rewards


class InAirReward(RewardFunction[AgentID, GameState, float]):
    def reset(self, agents, initial_state, shared_info):
        pass

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        return {agent: float(not state.cars[agent].on_ground) for agent in agents}


class VelocityBallToGoalReward(RewardFunction[AgentID, GameState, float]):
    def reset(self, agents, initial_state, shared_info):
        pass

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        rewards = {}
        for agent in agents:
            car = state.cars[agent]
            goal_y = common_values.BACK_NET_Y if car.is_blue else -common_values.BACK_NET_Y
            pos_diff = np.array([0, goal_y, 0]) - state.ball.position
            dir_to_goal = pos_diff / np.linalg.norm(pos_diff)
            vel_toward_goal = np.dot(state.ball.linear_velocity, dir_to_goal)
            rewards[agent] = max(vel_toward_goal / common_values.BALL_MAX_SPEED, 0)
        return rewards


class StrongTouchReward(RewardFunction[AgentID, GameState, float]):
    def __init__(self, min_change: float = 300.0):
        self.min_change = min_change
        self.prev_ball = None

    def reset(self, agents, initial_state, shared_info):
        self.prev_ball = initial_state.ball

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        rewards = {agent: 0.0 for agent in agents}
        change = np.linalg.norm(state.ball.linear_velocity - self.prev_ball.linear_velocity)
        for agent, car in state.cars.items():
            if car.ball_touches > 0 and change > self.min_change:
                rewards[agent] = (change / common_values.BALL_MAX_SPEED) ** 0.5
        self.prev_ball = state.ball
        return rewards


class FlickReward(RewardFunction[AgentID, GameState, float]):
    """A flip begun near the ball, then a touch within half a second."""

    def reset(self, agents, initial_state, shared_info):
        self.timers = {agent: 0 for agent in agents}
        self.previous = initial_state

    def _near(self, car: Car, state: GameState) -> bool:
        return np.linalg.norm(car.physics.position - state.ball.position) < 400

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        rewards = {}
        for agent in agents:
            car = state.cars[agent]
            before = self.previous.cars[agent]
            began = car.has_flipped and not before.has_flipped
            if began and self._near(car, state):
                self.timers[agent] = 8
            elif self.timers[agent] > 0:
                self.timers[agent] -= 1
            rewards[agent] = 1.0 if car.ball_touches and self.timers[agent] > 0 else 0.0
        self.previous = state
        return rewards


class GoalSpeedReward(RewardFunction[AgentID, GameState, float]):
    def reset(self, agents, initial_state, shared_info):
        self.speed = np.linalg.norm(initial_state.ball.linear_velocity)

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        out = {}
        for agent in agents:
            if state.goal_scored and state.scoring_team == state.cars[agent].team_num:
                out[agent] = 1 + self.speed / common_values.BALL_MAX_SPEED
            elif state.goal_scored:
                out[agent] = -1
            else:
                out[agent] = 0
        self.speed = np.linalg.norm(state.ball.linear_velocity)
        return out


class CrowdReward(RewardFunction[AgentID, GameState, float]):
    def reset(self, agents, initial_state, shared_info):
        pass

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        rewards = {}
        for agent in agents:
            car = state.cars[agent]
            opponents = [c for a, c in state.cars.items() if c.team_num != car.team_num]
            heights = [c.physics.position[2] for c in opponents]
            close = sum(np.linalg.norm(c.physics.position - car.physics.position) < 1500 for c in opponents)
            rewards[agent] = max(heights) / common_values.CEILING_Z - 0.1 * close
        return rewards
