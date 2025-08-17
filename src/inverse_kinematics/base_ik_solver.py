from abc import ABC, abstractmethod
from typing import Optional, List, Union
import numpy as np

class IKSolverBase(ABC):
    @abstractmethod
    def compute_jacobian(self, joint_angles: np.ndarray) -> np.ndarray:
        """
        Numerically compute the Jacobian matrix for the current joint angles.
        Returns:
            J (6x6 np.ndarray): Jacobian matrix (position + orientation)
        """
        pass

    @abstractmethod
    def solve(
        self,
        target_pose: np.ndarray,
        initial_angles: Optional[Union[List[float], np.ndarray]] = None
    ) -> np.ndarray:
        """
        Numerically solve for joint angles to reach the target end-effector pose.
        Args:
            target_pose (np.ndarray): Desired 4x4 pose matrix.
            initial_angles (list/array): Optional initial guess.
        Returns:
            angles (np.ndarray): Solution joint angles.
        """
        pass

    @abstractmethod
    def solve_multiple(
        self,
        target_pose: np.ndarray,
        num_solutions: int = 5
    ) -> List[np.ndarray]:
        """
        Find multiple IK solutions by randomizing initial guesses.
        Returns:
            solutions (list of np.ndarray): List of valid joint angle solutions.
        """
        pass

    @abstractmethod
    def select_optimal_solution(
        self,
        solutions: List[np.ndarray],
        current_angles: Optional[Union[List[float], np.ndarray]] = None
    ) -> np.ndarray:
        """
        Select the IK solution closest to the current joint configuration.
        Args:
            solutions (list of np.ndarray): List of IK solutions.
            current_angles (list/array): Current joint angles.
        Returns:
            optimal_solution (np.ndarray): The best solution.
        """
        pass