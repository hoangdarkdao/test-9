from __future__ import annotations
import random
import copy
from pymoo.indicators.hv import Hypervolume
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
import math
from copy import deepcopy
import numpy as np
from typing import List, Tuple, Any, Optional

class MCTSNode:
    def __init__(self, algorithm, code, obj: List[float], individual=None, depth=0, is_root=False, parent=None, visit=0, raw_info=None):
        self.algorithm = algorithm
        self.code: str = code
        self.parent: MCTSNode = parent
        self.individual = individual
        self.depth: int = depth
        self.rewards_collected: List[List[float]] = []
        self.children: List[MCTSNode] = []
        self.children_info: List[dict] = []
        self.visits: int = visit
        self.subtree: List[MCTSNode] = []
        self.raw_info: List[MCTSNode] = raw_info
        self.reward_vector: List[float] = np.array(obj)

    def add_child(self, child_node: MCTSNode):
        self.children.append(child_node)

    def __repr__(self):
        return f"MCTSNode(answer={self.algorithm}, visits={self.visits})"


class MCTS:
    def __init__(self, root_answer: Any, num_objectives: int, exploration_constant_0: float = 0.1, alpha: float = 0.5):
        self.exploration_constant_0 = exploration_constant_0
        self.num_objectives = num_objectives
        self.max_depth = 10
        self.epsilon = 1e-10
        self.alpha = alpha
        self.root = MCTSNode(algorithm=root_answer, code=root_answer, obj=[0.0] * num_objectives,
                             is_root=True)
        self.global_pareto_front: List[List[float, float]] = []
        self.rewards = []
        self.selected_nodes: List[MCTSNode] = []
        self.rank_list = []
        
    @staticmethod
    def dominates(reward_a: List[float], reward_b: List[float]) -> bool:
        '''
        Args:
            Minimization problem: a dominates b if a is better (smaller) than b in at least one objective and not worse in others.
        '''
        if reward_a is None or reward_b is None:
            return False
        
        is_strictly_better_on_at_least_one = False
        for i in range(len(reward_a)):
            if reward_a[i] > reward_b[i]:
                return False
            if reward_a[i] < reward_b[i]:
                is_strictly_better_on_at_least_one = True
        return is_strictly_better_on_at_least_one

    @staticmethod
    def is_non_dominated(rewards: List[List[float]], new_reward: List[float]) -> bool:
        for r in rewards:
            if MCTS.dominates(r, new_reward):
                return False
        return True
    
    def update_pareto_front(self, new_reward: List[float]) -> List[List[float]]:
        """
        Updates the global Pareto front with a new reward vector,
        maintaining only non-dominated solutions.
        """
        if not self.is_non_dominated(self.global_pareto_front, new_reward):
            print(f"Dominated solution, pareto front keep the same, pareto front is: {self.global_pareto_front}")
            return self.global_pareto_front

        updated_front = [r for r in self.global_pareto_front if not self.dominates(new_reward, r)]
        updated_front.append(new_reward)
        self.global_pareto_front = updated_front
        
        print(f"Updated pareto front: {self.global_pareto_front}")
        return self.global_pareto_front

    def backpropagate(self, node: MCTSNode, reward_vector: List[float]):
        current_node = node
        while current_node:
            current_node.visits += 1
            current_node.rewards_collected.append(reward_vector)
            current_node = current_node.parent

    def _calculate_multi_objective_ucb(self, child: MCTSNode, parent_visits: int) -> List[float, float]:
        avg_reward = []
        for i in range(self.num_objectives):
            avg = sum(r[i] for r in child.rewards_collected) / child.visits if child.visits > 0 else 0.0
            avg_reward.append(avg)
            
        print(f"Avg_reward for dim before normalization: {avg_reward}")
        
        exploration_term = self.exploration_constant_0 * math.sqrt(
            math.log(parent_visits + 1) / (child.visits + self.epsilon)
        )
        print(f"Exploration term: {exploration_term}")
        ucb_vector = [obj - exploration_term for obj in avg_reward]  # For minimization
        
        print(f"Final UCB Vector: {ucb_vector}")
        return ucb_vector 
    
    def best_child(self, node: MCTSNode) -> Optional[MCTSNode]:
        if not node.children:
            return None

        best_child = None
        best_weighted_sum = float('inf')  # Initialize to infinity for minimization

        print(f"\nEvaluating {len(node.children)} children for node with {node.visits} visits")
        
        children_info = []
        for i, child in enumerate(node.children):
            print(f"\n--- Child {i+1} ---")
            print(f"Visits: {child.visits}")
            if child.visits == 0:
                return child
            
            r_sa = self._calculate_multi_objective_ucb(child, node.visits)
            print(f"UCB vector (r_sa): {r_sa}")
            children_info.append({"index": i, "child": child, "r_sa": r_sa})

        F = np.array([info["r_sa"] for info in children_info])
        nds = NonDominatedSorting()
        fronts = nds.do(F)
        
        print(f"Non-dominated fronts: {fronts}")
        first_front_indices = fronts[0]
        if len(first_front_indices) > 0:
            for idx in first_front_indices:
                child_info = children_info[idx]
                r_sa = child_info["r_sa"]
                weighted_sum = (r_sa[0] + r_sa[1]) / 2  # Trung bình của 2 objectives
                print(f"Child {idx+1} average ( (ucb_1 + ucb_2) / 2 ): {weighted_sum:.4f}")
                
                if weighted_sum < best_weighted_sum:
                    best_weighted_sum = weighted_sum
                    best_child = child_info["child"]
                    print(f"→ Child {idx+1} is the new best candidate with average {best_weighted_sum:.4f}")
        
        if best_child is None:
            for child_info in children_info:
                r_sa = child_info["r_sa"]
                weighted_sum = (r_sa[0] + r_sa[1]) / 2
                print(f"Child {child_info['index']+1} average ( (ucb_1 + ucb_2) / 2 ): {weighted_sum:.4f}")
                
                if weighted_sum < best_weighted_sum:
                    best_weighted_sum = weighted_sum
                    best_child = child_info["child"]
                    print(f"→ Child {child_info['index']+1} is the new best candidate with average {best_weighted_sum:.4f}")
        
        print(f"\nFinal selection → best child with average = {best_weighted_sum:.4f}")
        return best_child