import numpy as np
import pytest
from src.robot_arm import DHParameter, JointLimits, RobotArm
from src.inverse_kinematics.dls_ik_solver import DampedLeastSquaresIKSolver
from src.inverse_kinematics.ik_config_loader import load_ik_config_from_yaml


def make_robot():
    # DH parameters from your example (angles in degrees, converted to radians)
    dh_params = [
        DHParameter(a=0, alpha=np.deg2rad(-90), d=1, theta=0),
        DHParameter(a=1, alpha=0, d=0, theta=0),
        DHParameter(a=1, alpha=0, d=0, theta=0),
        DHParameter(a=0, alpha=np.deg2rad(-90), d=1, theta=0),
        DHParameter(a=0, alpha=np.deg2rad(90), d=0, theta=0),
        DHParameter(a=0, alpha=0, d=0, theta=0),
    ]
    joint_limits = [JointLimits(-np.pi, np.pi) for _ in range(6)]
    return RobotArm(dh_params, joint_limits)


DUMMY_ROBOT = make_robot()
IK_CONFIG = load_ik_config_from_yaml("config/ik_config.yaml")


def test_ik_solver_reaches_target():
    robot = DUMMY_ROBOT
    solver = DampedLeastSquaresIKSolver(robot, ik_config=IK_CONFIG)
    target_pose = np.eye(4)
    target_pose[0, 3] = 2
    target_pose[1, 3] = 0
    target_pose[2, 3] = 1
    angles = solver.solve(target_pose)
    assert all(
        limit.is_within_limits(angle)
        for angle, limit in zip(angles, robot.joint_limits)
    )
    robot.set_joint_angles(angles)
    np.testing.assert_allclose(
        robot.get_end_effector_position(), target_pose[:3, 3], atol=1e-3
    )


def test_ik_solver_multiple_solutions():
    robot = DUMMY_ROBOT
    solver = DampedLeastSquaresIKSolver(robot, ik_config=IK_CONFIG)
    target_pose = np.eye(4)
    target_pose[0, 3] = 2
    target_pose[1, 3] = 0
    target_pose[2, 3] = 1
    solutions = solver.solve_multiple(target_pose, num_solutions=3)
    assert len(solutions) > 1, "Expected multiple IK solutions, but found less."
    for sol in solutions:
        assert all(
            limit.is_within_limits(angle)
            for angle, limit in zip(sol, robot.joint_limits)
        )
        robot.set_joint_angles(sol)
        np.testing.assert_allclose(
            robot.get_end_effector_position(), target_pose[:3, 3], atol=1e-3
        )


def test_ik_solver_select_optimal_solution():
    solutions = [
        np.deg2rad([0, 90, 0, 0, 0, 0]),
        np.deg2rad([0, 90, -180, 180, 0, 180]),
        np.deg2rad([0, 90, 0, 180, 0, 180]),
    ]
    solver = DampedLeastSquaresIKSolver(DUMMY_ROBOT, ik_config=IK_CONFIG)
    # Test for Solution 1 as current
    current_angles = np.deg2rad([0, 90, 0, 0, 0, 0])
    optimal = solver.select_optimal_solution(solutions, current_angles)
    assert np.allclose(optimal, solutions[0], atol=1e-6)
    # Test for Solution 2 as current
    current_angles = np.deg2rad([0, 90, -180, 180, 0, 180])
    optimal = solver.select_optimal_solution(solutions, current_angles)
    assert np.allclose(optimal, solutions[1], atol=1e-6)
    # Test for Solution 3 as current
    current_angles = np.deg2rad([0, 90, 0, 180, 0, 180])
    optimal = solver.select_optimal_solution(solutions, current_angles)
    assert np.allclose(optimal, solutions[2], atol=1e-6)


def test_ik_solver_singularity():
    robot = DUMMY_ROBOT
    solver = DampedLeastSquaresIKSolver(robot, ik_config=IK_CONFIG)
    # Set all joint angles to zero (fully extended, possible singularity)
    singular_angles = np.zeros(6)
    robot.set_joint_angles(singular_angles)
    # Target pose that is reachable from singular position
    target_pose = np.eye(4)
    target_pose[0, 3] = 2
    target_pose[1, 3] = 0
    target_pose[2, 3] = 1
    angles = solver.solve(target_pose, initial_angles=singular_angles)
    assert all(
        limit.is_within_limits(angle)
        for angle, limit in zip(angles, robot.joint_limits)
    )
    robot.set_joint_angles(angles)
    np.testing.assert_allclose(
        robot.get_end_effector_position(), target_pose[:3, 3], atol=1e-3
    )


def test_ik_solver_unreachable_pose():
    robot = DUMMY_ROBOT
    solver = DampedLeastSquaresIKSolver(robot, ik_config=IK_CONFIG)
    singular_angles = np.zeros(6)
    robot.set_joint_angles(singular_angles)
    unreachable_pose = np.eye(4)
    unreachable_pose[0, 3] = 2.12  # Just outside workspace
    unreachable_pose[1, 3] = 0
    unreachable_pose[2, 3] = 1
    with pytest.raises((RuntimeError, ValueError)):
        print(solver.solve(unreachable_pose, initial_angles=singular_angles))
