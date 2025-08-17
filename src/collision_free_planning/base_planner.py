from abc import ABC, abstractmethod
from typing import Any, List
import numpy as np


class PlannerBase(ABC):
    @abstractmethod
    def extract_path(self, goal_idx: int) -> List[np.ndarray]:
        """
        Backtrack from goal_idx to start using parents, return reversed path.
        """
        pass

    @abstractmethod
    def plan(self, q_start: np.ndarray, q_goal: np.ndarray) -> Any:
        """Plan a path from q_start to q_goal. Returns a result object or path."""
        pass

    @abstractmethod
    def visualise(self, interval: int = 100):
        """
        Visualize the planned path using the robot's animate_motion function and plot obstacles.
        Args:
            interval (int): Animation frame interval in ms.
        """
        pass
