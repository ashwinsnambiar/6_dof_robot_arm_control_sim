import numpy as np
from typing import List, Optional
from src.collision_free_planning.collision import CollisionChecker
from src.collision_free_planning.rrt_utils import PlanResult, RRTConfig, joint_metric, sample_config, nearest_index, steer

class RRTPlanner:
    def __init__(self, checker: CollisionChecker, cfg: RRTConfig, weights: Optional[np.ndarray] = None):
        """
        Args:
            checker (CollisionChecker): Collision checker object.
            cfg (RRTConfig): RRT configuration parameters.
            weights (Optional[np.ndarray]): Optional joint weights for metric.
        """
        self.checker = checker
        self.cfg = cfg
        self.weights = weights
        self.joint_limits = checker.robot.joint_limits_array
        self.rng = np.random.default_rng(cfg.rng_seed)
        self.nodes: List[np.ndarray] = []
        self.parents: List[int] = []

    def extract_path(self, goal_idx: int) -> List[np.ndarray]:
        """
        Backtrack from goal_idx to start using parents, return reversed path.
        """
        path = []
        idx = goal_idx
        while idx != -1:
            path.append(self.nodes[idx])
            idx = self.parents[idx]
        return path[::-1]

    def plan(self, q_start: np.ndarray, q_goal: np.ndarray) -> PlanResult:
        """
        Run RRT planning from q_start to q_goal.
        """
        result = PlanResult(success=False, path=[], iters=0, status_message='', best_idx=0, best_dist=float('inf'))

        # Validate start/goal
        if not self.checker.is_configuration_free(q_start):
            print("Warning: q_start is in collision!")
        if not self.checker.is_configuration_free(q_goal):
            print("Warning: q_goal is in collision!")

        self.nodes = [q_start.copy()]
        self.parents = [-1]
        best_idx = 0
        best_dist = joint_metric(q_start, q_goal, self.weights)

        for iters in range(self.cfg.max_iters):
            q_rand = sample_config(self.rng, self.joint_limits, q_goal, self.cfg.goal_bias, self.checker, self.cfg.max_sampling_attempts)
            i_near = nearest_index(self.nodes, q_rand, self.weights)
            q_near = self.nodes[i_near]
            q_new = steer(q_near, q_rand, self.cfg.step_size, self.joint_limits, self.weights)
            if self.checker.is_edge_free(q_near, q_new, self.cfg.edge_resolution):
                self.nodes.append(q_new)
                self.parents.append(i_near)
                dist_to_goal = joint_metric(q_new, q_goal, self.weights)
                if dist_to_goal < best_dist:
                    best_dist = dist_to_goal
                    best_idx = len(self.nodes) - 1
                if dist_to_goal <= self.cfg.goal_tolerance and self.checker.is_edge_free(q_new, q_goal, self.cfg.edge_resolution):
                    self.nodes.append(q_goal.copy())
                    self.parents.append(len(self.nodes) - 2)
                    path = self.extract_path(len(self.nodes) - 1)
                    result.success = True
                    result.path = path
                    result.iters = iters + 1
                    result.status_message = "goal reached"
                    result.best_idx = len(self.nodes) - 1
                    result.best_dist = dist_to_goal
                    return result
        # Failure: return best found
        path = self.extract_path(best_idx)
        result.success = False
        result.path = path
        result.iters = self.cfg.max_iters
        result.status_message = "max_iters exceeded"
        result.best_idx = best_idx
        result.best_dist = best_dist
        return result
