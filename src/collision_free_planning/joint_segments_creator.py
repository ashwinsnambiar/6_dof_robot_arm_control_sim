import numpy as np
from src.robot_arm import RobotArm
from typing import Optional, List, Tuple


def joint_positions(
    q: np.ndarray, robot: Optional[RobotArm] = None
) -> List[np.ndarray]:
    """
    Returns the positions of all joint origins (p0 to p6) for the given joint angles q.
    Args:
        q (np.ndarray): Joint angles, shape (6,)
        robot (RobotArm, optional): RobotArm instance. If None, raises ValueError.
    Returns:
        List of np.ndarray, each shape (3,): [p0, ..., p6]
    """
    if robot is None:
        raise ValueError("A RobotArm instance must be provided.")
    robot.set_joint_angles(q)
    _, transforms = robot.forward_kinematics()
    positions = [np.array([0.0, 0.0, 0.0])]  # base origin
    for T in transforms:
        positions.append(T[:3, 3])
    return positions


def link_segments(
    q: np.ndarray, robot: Optional[RobotArm] = None
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Returns the list of link segments as tuples of joint positions.
    Args:
        q (np.ndarray): Joint angles, shape (6,)
        robot (RobotArm, optional): RobotArm instance. If None, raises ValueError.
    Returns:
        List of tuples: [(p0, p1), (p1, p2), ..., (p5, p6)]
    """
    positions = joint_positions(q, robot)
    segments = [(positions[i], positions[i + 1]) for i in range(len(positions) - 1)]
    return segments
