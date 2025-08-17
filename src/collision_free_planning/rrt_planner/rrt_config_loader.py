from dataclasses import dataclass
from typing import Optional
import yaml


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
