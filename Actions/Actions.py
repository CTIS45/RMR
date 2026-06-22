import numpy as np
from enum import Enum, unique
from typing import List
import random


@unique
class Node_Type(str, Enum):
    USER_QUESTION = "USER_QUESTION"
    REPHRASED_USER_QUESTION = "REPHRASED_USER_QUESTION"
    DIRECT_ANSWER = "DIRECT_ANSWER"
    OST_STEP = "OST_STEP"
    REMAIN_ST_STEP = "REMAIN_ST_STEP"
    CPD = "Code_Paradigm_Decompose"


class ActionStats:
    def __init__(self, action_type: Node_Type):
        self.action_name = action_type
        self.alpha = 1.0
        self.beta = 1.0

    def to_dict(self) -> dict:
        return {
            "action_name": self.action_name.value,
            "alpha": self.alpha,
            "beta": self.beta,
        }


class ActionManager:
    def __init__(self, random_prob: float, use_action_reward: bool, verbose: bool):
        self.stats = {type: ActionStats(type) for type in Node_Type}
        self.random_prob = random_prob
        self.use_action_reward = use_action_reward
        self.verbose = verbose

    def get_stats(self, action_type: Node_Type) -> ActionStats:
        return self.stats[action_type]

    def get_all_stats(self) -> List[ActionStats]:
        return [stat.to_dict() for stat in self.stats.values()]

    def update_action_stats(self, action_type: Node_Type, reward: float):
        stats = self.get_stats(action_type)
        if reward > 0:
            stats.alpha += reward
            stats.beta += (1 - reward) if reward < 1 else 0

    def select_best_action(self, valid_actions: List[Node_Type]) -> Node_Type:
        if not self.use_action_reward or random.random() < self.random_prob:
            return random.choice(valid_actions)

        best_action = None
        max_sampled_score = -1.0

        for action_type in valid_actions:
            stats = self.get_stats(action_type)
            sampled_score = np.random.beta(stats.alpha, stats.beta)
            if sampled_score > max_sampled_score:
                max_sampled_score = sampled_score
                best_action = action_type

        return best_action


