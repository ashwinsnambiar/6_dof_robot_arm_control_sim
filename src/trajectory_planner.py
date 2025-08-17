import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from src.inverse_kinematics.base_ik_solver import IKSolverBase
from typing import List


class TrajectoryPlanner:
    """
    Generates a Cartesian path trajectory between start and end poses.
    Each pose is [x, y, z, roll, pitch, yaw].
    """

    def __init__(self, steps: int = 50) -> None:
        self.steps: int = steps

    def interpolate(
        self, start_pose: np.ndarray, end_pose: np.ndarray
    ) -> List[np.ndarray]:
        """
        Generates a Cartesian path trajectory:
        - Linearly interpolates position (x, y, z)
        - Uses SLERP for orientation (roll, pitch, yaw)
        Returns a list of poses.
        """
        start_pose = np.array(start_pose)
        end_pose = np.array(end_pose)
        trajectory = []

        # Split position and orientation
        pos_start, pos_end = start_pose[:3], end_pose[:3]
        rpy_start, rpy_end = start_pose[3:], end_pose[3:]

        # SLERP for orientation
        key_times = [0, 1]
        key_rots = R.from_euler("xyz", [rpy_start, rpy_end])
        slerp = Slerp(key_times, key_rots)

        times = np.linspace(0, 1, self.steps)
        interp_rots = slerp(times)

        for idx, t in enumerate(times):
            pos = (1 - t) * pos_start + t * pos_end
            rpy = interp_rots[idx].as_euler("xyz").tolist()
            trajectory.append(pos.tolist() + rpy)

        return trajectory

    def plan_cartesian_space_trajectory(
        self,
        start_pose: np.ndarray,
        end_pose: np.ndarray,
        ik_solver: IKSolverBase,
        num_solutions: int = 5,
    ) -> List[np.ndarray]:
        """
        Plans a cartesian space trajectory using inverse kinematics for each Cartesian waypoint.
        - ik_solver: instance with solve_multiple and select_optimal_solution methods
        - num_solutions: number of IK solutions to consider per waypoint (default: 5)
        Returns a list of joint angle lists.
        """
        cartesian_path = self.interpolate(start_pose, end_pose)
        joint_trajectory = []
        current_angles = None

        for pose in cartesian_path:
            # Convert pose to 4x4 transformation matrix as required by IK solver
            position = pose[:3]
            orientation = R.from_euler("xyz", pose[3:]).as_matrix()
            target_pose = np.eye(4)
            target_pose[:3, :3] = orientation
            target_pose[:3, 3] = position

            solutions = ik_solver.solve_multiple(
                target_pose, num_solutions=num_solutions
            )
            if not solutions:
                raise RuntimeError(f"No IK solution found for pose {pose}")
            optimal = ik_solver.select_optimal_solution(solutions, current_angles)
            joint_trajectory.append(optimal)
            current_angles = optimal

        return joint_trajectory
