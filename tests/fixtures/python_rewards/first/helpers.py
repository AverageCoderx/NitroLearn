# ruff: noqa
# Written for NitroLearn's tests: rewards as people write them for RLGym 1.
import numpy as np
from rlgym_sim.utils.common_values import BLUE_GOAL_CENTER, ORANGE_GOAL_CENTER

SUPERSONIC = 2200
KPH_TO_VEL = 250 / 9


def distance(a, b):
    return np.linalg.norm(a - b)


def own_goal_of(player):
    return np.array(BLUE_GOAL_CENTER if player.team_num == 0 else ORANGE_GOAL_CENTER)
