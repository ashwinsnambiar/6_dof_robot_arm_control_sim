from dataclasses import dataclass
import numpy as np
from src.collision_free_planning.collision import CollisionChecker
from typing import List, Optional
import yaml

def joint_metric(q1: np.ndarray, q2: np.ndarray, weights: Optional[np.ndarray] = None) -> float:
    """
    Weighted Euclidean distance between two joint vectors.
    """
    if weights is None:
        weights = np.ones_like(q1)
    return float(np.linalg.norm((q1 - q2) * weights))

def sample_config(rng, joint_limits: np.ndarray, goal: np.ndarray, goal_bias: float, checker: CollisionChecker, max_attempts: int = 20) -> np.ndarray:
    """
    Sample a joint configuration. With probability goal_bias, return goal (clipped to limits).
    Otherwise, sample uniformly within joint limits. Optionally reject if in collision (up to try_limit).
    Raises RuntimeError if no collision-free configuration is found.
    """
    for _ in range(max_attempts):
        if rng.uniform() < goal_bias:
            q = np.clip(goal, joint_limits[:, 0], joint_limits[:, 1])
        else:
            q = rng.uniform(joint_limits[:, 0], joint_limits[:, 1])
        if not checker.is_configuration_free(q):
            continue
        return q
    raise RuntimeError("Failed to sample a collision-free configuration after {} attempts.".format(max_attempts))

def nearest_index(tree: List[np.ndarray], q_rand: np.ndarray, weights: Optional[np.ndarray] = None) -> int:
    """
    Find the index of the nearest configuration in the tree to q_rand under the joint metric.
    """
    dists = [joint_metric(q, q_rand, weights) for q in tree]
    return int(np.argmin(dists))

def steer(q_near: np.ndarray, q_rand: np.ndarray, step_size: float, joint_limits: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Move from q_near toward q_rand by at most step_size under the joint metric, clipped to joint limits.
    """
    direction = q_rand - q_near
    if weights is None:
        weights = np.ones_like(q_near)
    norm = np.linalg.norm(direction * weights)
    if norm < 1e-8:
        q_new = q_near.copy()
    else:
        scale = min(float(step_size / norm), 1.0)
        q_new = q_near + direction * scale
    q_new = np.clip(q_new, joint_limits[:, 0], joint_limits[:, 1])
    return q_new

@dataclass
class PlanResult:
    success: bool
    path: List[np.ndarray]
    iters: int
    status_message: str
    best_idx: int
    best_dist: float

@dataclass
class RRTConfig:
    step_size: float = 0.1
    edge_resolution: float = 0.02
    goal_bias: float = 0.08
    goal_tolerance: float = 0.05
    max_iters: int = 20000
    clearance: float = 0.02
    rng_seed: Optional[int] = None
    max_sampling_attempts: int = 20

def load_rrt_config_from_yaml(path: str) -> RRTConfig:
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return RRTConfig(**data)
