"""
A minimal implementation of Monte Carlo tree search (MCTS) in Python 3
Luke Harold Miles, July 2019, Public Domain Dedication
See also https://en.wikipedia.org/wiki/Monte_Carlo_tree_search
https://gist.github.com/qpwo/c538c6f73727e254fdc7fab81024f6e1
"""

from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Dict, List
import math, random

from utils import *

node_cnt = 0


def verbose_print(s: str, verbose: bool):
    if verbose:
        print(s)


class MCTS_Node(ABC):
    """
    A representation of a single board state.
    MCTS works by constructing a tree of these Nodes.
    Could be e.g. a chess or checkers board state.
    """

    def __init__(self) -> None:
        super().__init__()

        global node_cnt
        self.id = node_cnt
        node_cnt += 1

        self.rollout_id = None

    def set_rollout_id(self, rollout_id: int):
        self.rollout_id = rollout_id

    @abstractmethod
    def find_children(self, rollout_id: int, specific_action=None):
        "All possible successors of this board state"
        raise NotImplementedError

    @abstractmethod
    def is_terminal(self):
        "Returns True if the node has no children"
        raise NotImplementedError

    @abstractmethod
    def calculate_reward(self):
        "Assumes `self` is terminal node. 1=win, 0=loss, .5=tie, etc"
        raise NotImplementedError

    @abstractmethod
    def skip_backprop(self):
        "If True, the reward of this node will not be accumulated in the backpropagation step."
        raise NotImplementedError


class MCTS_Searcher:
    "Monte Carlo tree searcher. First rollout the tree then choose a move."

    def __init__(
        self,
        exploration_weight: float,
        weight_scheduler: str,
        num_rollouts: int,
        alpha: float,
        k: float,
        difficulty: float,
        use_complexity_reward: bool,
        action_manager: ActionManager,
        verbose: bool = False,
    ):
        self.Q: Dict[MCTS_Node, float] = defaultdict(
            lambda: 0.0
        )  # total reward of each node
        self.N: Dict[MCTS_Node, int] = defaultdict(
            lambda: 0
        )  # total visit count for each node
        self.parent2children: Dict[MCTS_Node, List[MCTS_Node]] = (
            dict()
        )  # children of each node

        #! explored = expanded + simulated, i.e. has seen terminal at least once, i.e. we can calculate its UCT value, i.e. has Q and N
        self.explored_nodes = set()

        self.exploration_weight = exploration_weight
        self.weight_scheduler = weight_scheduler
        self.num_rollouts = num_rollouts

        self.verbose = verbose

        # 难度深度奖励
        self.alpha = alpha
        self.k = k
        self.use_complexity_reward = use_complexity_reward
        self.difficulty = difficulty

        self.action_manager = action_manager

    # 选一个节点扩展, 然后模拟, 返回得到的路径中最后一个节点
    def do_rollout(self, root_node: MCTS_Node, rollout_id: int):
        "Make the tree one layer better. (Train for one iteration.)"
        verbose_print("==> Selecting a node...", self.verbose)
        path_1 = self._select(root_node, rollout_id)
        leaf = path_1[-1]
        verbose_print(f"==> Expanding node {leaf.id}...", self.verbose)
        # _expand 只会向下扩展一层
        self._expand(leaf, rollout_id)
        verbose_print(f"==> Simulating node {leaf.id}...", self.verbose)
        # 选择_expand扩展出的一个child node一直走到terminal
        # path_2 不应该包含 leaf
        path_2 = self._simulate(leaf, rollout_id)
        verbose_print(f"==> Backpropagating...", self.verbose)
        self._backpropagate(path_1 + path_2)
        try:
            return path_2[-1]
        except:
            return path_1[-1]

    def _select(self, node: MCTS_Node, rollout_id: int) -> List[MCTS_Node]:
        "Find an unexplored descendent of `node`"
        path = []
        while True:
            path.append(node)
            # case 1: a node does not have children, then select the node itself
            if node not in self.parent2children.keys():
                return path

            # case 2: a node has children but not all children have been explored, then randomly select an unexplored child
            # unexplored = set(self.parent2children[node]) - self.explored_nodes   # `set` introduces randomness
            unexplored = [
                n for n in self.parent2children[node] if n not in self.explored_nodes
            ]
            if unexplored:
                # NOTE 选择最优动作
                best_action = self.action_manager.select_best_action(
                    [n.node_type for n in unexplored]
                )
                best_action_nodes = [
                    n for n in unexplored if n.node_type == best_action
                ]
                n = random.choice(best_action_nodes)
                path.append(n)
                return path

            # case 3: a node has children and all children have been explored, then select one child and go to the next layer
            node = self._uct_select(node, rollout_id)

    def _expand(self, node: MCTS_Node, rollout_id: int):
        "Update the `children` dict with the children of `node`"
        if node in self.explored_nodes:
            return  # already expanded

        if node.is_terminal():
            self.explored_nodes.add(node)
            return  # terminal node is non-expandable

        self.parent2children[node] = node.find_children(rollout_id)

    def _simulate(self, node: MCTS_Node, rollout_id: int) -> List[MCTS_Node]:
        "Returns the reward for a random simulation (to completion) of `node`"
        path = []
        cur_node = node
        while True:
            if cur_node.is_terminal():
                self.explored_nodes.add(node)
                return path

            # 先选择最佳action, 只扩展最佳action child, 而不是贪心扩展
            valid_actions = cur_node.get_valid_actions()
            best_action = self.action_manager.select_best_action(
                [action for action in valid_actions]
            )
            assert (
                best_action is not None
            ), f"valid_actions is empty for node {cur_node.id}"

            verbose_print(
                f"==> Simulate selecting best action: {best_action}", self.verbose
            )

            if cur_node not in self.parent2children.keys():
                # 如果当前node有child, 直接返回所有child, 如果没有, 根据best action创建对应node
                self.parent2children[cur_node] = cur_node.find_children(
                    rollout_id, best_action
                )

            child_nodes = self.parent2children[cur_node]
            # NOTE 选择最优动作
            best_action_nodes = [n for n in child_nodes if n.node_type == best_action]
            # 保险机制, 以免最优动作已无法生成child
            if not best_action_nodes:
                best_action_nodes = child_nodes

            cur_node = random.choice(best_action_nodes)
            path.append(cur_node)

    def _backpropagate(self, path: List[MCTS_Node]):
        "Send the reward back up to the ancestors of the leaf"
        leaf = path[-1]
        # 有可能不是direct answer, 可能是到达最大深度被停止了
        leaf_depth = leaf.depth
        reward = leaf.calculate_reward()
        if self.use_complexity_reward:
            reward = self._calculate_complexity_reward(
                q=reward,
                depth=leaf_depth,
                difficulty=self.difficulty,
                alpha=self.alpha,
                k=self.k,
            )

        # NOTE 确保每种nodetype只被update一次
        exploded_node_type = set()
        for node in reversed(path):
            self.Q[node] += reward
            # NOTE 更新动作得分
            if node.node_type not in exploded_node_type:
                exploded_node_type.add(node.node_type)
                self.action_manager.update_action_stats(
                    action_type=node.node_type, reward=reward
                )
                verbose_print(
                    f"===> Updating action {node.node_type}: reward={reward}, node_status={self.action_manager.get_stats(node.node_type).__dict__}",
                    self.verbose,
                )
            # 把reward累加到动作上
            self.N[node] += 1
            self.explored_nodes.add(node)

    # 动态调整探索权重
    def _get_weight(self, rollout_id: int):
        # start with exploration weight, end with 0.1 * exploration weight
        if self.weight_scheduler == "exp":
            return self.exploration_weight * (0.1 ** (rollout_id / self.num_rollouts))
        elif self.weight_scheduler == "lin":
            return self.exploration_weight * (
                1 - 0.9 * (rollout_id / self.num_rollouts)
            )
        elif self.weight_scheduler == "const":
            return self.exploration_weight

    def _uct_select(self, node: MCTS_Node, rollout_id: int):
        "Select a child of node, balancing exploration & exploitation"

        assert all(n in self.explored_nodes for n in self.parent2children[node])

        return max(
            self.parent2children[node],
            key=lambda n: self._compute_uct(
                parent_node=node, node=n, rollout_id=rollout_id
            ),
        )

    def _compute_uct(self, parent_node: MCTS_Node, node: MCTS_Node, rollout_id: int):
        "Upper confidence bound for trees"
        if parent_node is None:  # invalid UCT: the node is the root
            return 666
        else:
            if self.N[node] == 0:  # invalid UCT: the node has not been explored yet
                return 999
            else:
                weight = self._get_weight(rollout_id)
                uct_value = self.Q[node] / self.N[node] + weight * math.sqrt(
                    math.log(self.N[parent_node]) / self.N[node]
                )
                return uct_value

    # NOTE 越难的问题, 越深的节点应该得到更高的奖励
    def _calculate_complexity_reward(self, q, depth, difficulty, alpha, k):
        verbose_print(
            f"==> Original reward={q}, depth={depth}, difficulty={difficulty}, alpha={alpha}, k={k}",
            self.verbose,
        )

        # NOTE 用tanh是希望深度因素奖励尽快饱和
        raw_bonus = alpha * difficulty * math.tanh(depth / k)
        epsilon = 1e-9
        q_safe = max(epsilon, min(1.0 - epsilon, q))
        logit_q = math.log(q_safe / (1.0 - q_safe))
        logit_final = logit_q + raw_bonus
        q_final = 1.0 / (1.0 + math.exp(-logit_final))

        verbose_print(
            f"==> Calculating complexity reward..., reward={q_final}", self.verbose
        )
        return q_final
