from typing import Optional, List, Union
import numpy as np
from scipy.spatial.transform import Rotation
from src.inverse_kinematics.base_ik_solver import IKSolverBase
from src.inverse_kinematics.ik_config_loader import IKConfig
from src.robot_arm import RobotArm


class DampedLeastSquaresIKSolver(IKSolverBase):
    def __init__(self, robot_arm: RobotArm, ik_config: IKConfig) -> None:
        self.robot_arm: RobotArm = robot_arm
        self.max_iters: int = ik_config.max_iters
        self.tolerance: float = ik_config.tolerance
        self.alpha: float = ik_config.alpha
        self.damping: float = ik_config.damping
        self.jacobian_eps: float = ik_config.jacobian_eps
        self.max_attempts_per_solution: int = ik_config.max_attempts_per_solution

    def compute_jacobian(self, joint_angles: np.ndarray) -> np.ndarray:
        """
        Numerically compute the Jacobian matrix for the current joint angles.
        Returns:
            J (6x6 np.ndarray): Jacobian matrix (position + orientation)
        """
        eps = self.jacobian_eps
        n = 6
        J = np.zeros((6, n))
        original_angles = np.array(joint_angles)
        self.robot_arm.set_joint_angles(original_angles)
        pos0 = self.robot_arm.get_end_effector_position()
        rot0 = Rotation.from_matrix(self.robot_arm.get_end_effector_pose()[:3, :3])

        for i in range(n):
            perturbed = original_angles.copy()
            perturbed[i] += eps
            self.robot_arm.set_joint_angles(perturbed)
            pos = self.robot_arm.get_end_effector_position()
            rot = Rotation.from_matrix(self.robot_arm.get_end_effector_pose()[:3, :3])
            # Position difference
            J[:3, i] = (pos - pos0) / eps
            # Orientation difference (rotation vector)
            rotvec = (rot * rot0.inv()).as_rotvec()
            J[3:, i] = rotvec / eps
        self.robot_arm.set_joint_angles(original_angles)
        return J

    def solve(
        self,
        target_pose: np.ndarray,
        initial_angles: Optional[Union[List[float], np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Numerically solve for joint angles to reach the target end-effector pose.
        Args:
            target_pose (np.ndarray): Desired 4x4 pose matrix.
            initial_angles (list/array): Optional initial guess.
        Returns:
            angles (np.ndarray): Solution joint angles.
        """
        if not self.robot_arm.is_within_workspace(target_pose[:3, 3]):
            raise ValueError("Target position is outside the robot's workspace.")

        if initial_angles is None:
            angles = np.array(self.robot_arm.current_joint_angles, dtype=float)
        else:
            angles = np.array(initial_angles, dtype=float)

        target_rot = Rotation.from_matrix(target_pose[:3, :3])
        for _ in range(self.max_iters):
            self.robot_arm.set_joint_angles(angles)
            pos_err = target_pose[:3, 3] - self.robot_arm.get_end_effector_position()
            current_rot = Rotation.from_matrix(
                self.robot_arm.get_end_effector_pose()[:3, :3]
            )
            rot_err = (target_rot * current_rot.inv()).as_rotvec()
            error = np.concatenate([pos_err, rot_err])
            if np.linalg.norm(error) < self.tolerance:
                if all(
                    limit.is_within_limits(angle)
                    for angle, limit in zip(angles, self.robot_arm.joint_limits)
                ):
                    return angles
                else:
                    raise ValueError("IK solution out of joint limits.")
            J = self.compute_jacobian(angles)
            # Damped least squares for stability
            JTJ = J.T @ J + self.damping * np.eye(6)
            delta = self.alpha * np.linalg.solve(JTJ, J.T @ error)
            angles += delta
            # Clamp to avoid exceeding joint limits, with small epsilon for floating-point errors
            epsilon = 1e-6
            joint_limits_min = [
                limit.min_angle for limit in self.robot_arm.joint_limits
            ]
            joint_limits_max = [
                limit.max_angle for limit in self.robot_arm.joint_limits
            ]
            angles = np.clip(
                angles,
                np.array(joint_limits_min) + epsilon,
                np.array(joint_limits_max) - epsilon,
            )
        raise RuntimeError("IK did not converge")

    def solve_multiple(
        self, target_pose: np.ndarray, num_solutions: int = 5
    ) -> List[np.ndarray]:
        """
        Find multiple IK solutions by randomizing initial guesses.
        Returns:
            solutions (list of np.ndarray): List of valid joint angle solutions.
        """
        solutions = []
        attempts = 0
        max_attempts = num_solutions * self.max_attempts_per_solution
        while len(solutions) < num_solutions and attempts < max_attempts:
            initial_angles = [
                np.random.uniform(limit.min_angle, limit.max_angle)
                for limit in self.robot_arm.joint_limits
            ]
            attempts += 1
            try:
                sol = self.solve(target_pose, initial_angles)
                if all(
                    limit.is_within_limits(angle)
                    for angle, limit in zip(sol, self.robot_arm.joint_limits)
                ):
                    # Avoid duplicates
                    if not any(np.allclose(sol, s, atol=1e-2) for s in solutions):
                        solutions.append(sol)
            except (RuntimeError, ValueError):
                continue
        return solutions

    def select_optimal_solution(
        self,
        solutions: List[np.ndarray],
        current_angles: Optional[Union[List[float], np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Select the IK solution closest to the current joint configuration.
        Args:
            solutions (list of np.ndarray): List of IK solutions.
            current_angles (list/array): Current joint angles.
        Returns:
            optimal_solution (np.ndarray): The best solution.
        """
        if not solutions:
            raise ValueError("No valid IK solutions found.")
        if current_angles is None:
            current_angles = np.array(self.robot_arm.current_joint_angles)
        else:
            current_angles = np.array(current_angles)
        # Choose solution with minimal joint-space distance to current
        distances = [np.linalg.norm(sol - current_angles) for sol in solutions]
        idx = np.argmin(distances)
        return solutions[idx]
