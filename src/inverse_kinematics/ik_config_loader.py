import yaml
from dataclasses import dataclass


@dataclass
class IKConfig:
    max_iters: int = 1000
    tolerance: float = 1e-4
    alpha: float = 0.1
    damping: float = 1e-6
    jacobian_eps: float = 1e-6
    max_attempts_per_solution: int = 50


def load_ik_config_from_yaml(path: str) -> IKConfig:
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return IKConfig(
        max_iters=int(data.get("max_iters")),
        tolerance=float(data.get("tolerance")),
        alpha=float(data.get("alpha")),
        damping=float(data.get("damping")),
        jacobian_eps=float(data.get("jacobian_eps")),
        max_attempts_per_solution=int(data.get("max_attempts_per_solution")),
    )
