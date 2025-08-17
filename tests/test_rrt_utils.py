import numpy as np
from src.collision_free_planning.planning_utils import (
    joint_metric,
    sample_config,
    nearest_index,
    steer,
)
from src.collision_free_planning.obstacles import make_sphere
from src.robot_arm import DHParameter, JointLimits, RobotArm
from src.collision_free_planning.collision import CollisionChecker

DUMMY_ROBOT = RobotArm(
    [DHParameter(a=10, alpha=0, d=0, theta=0) for _ in range(6)],
    [JointLimits(min_angle=-np.pi, max_angle=np.pi) for _ in range(6)],
)


def test_sample_config_respects_limits():
    rng = np.random.default_rng(42)
    joint_limits = np.array([[-1, 1]] * 6)
    goal = np.ones(6)
    spheres = [make_sphere([10, 10, 10], 1.0)]  # out of reach
    clearance = 0.1
    checker = CollisionChecker(robot=DUMMY_ROBOT, spheres=spheres, clearance=clearance)
    for _ in range(10):
        q = sample_config(rng, joint_limits, goal, goal_bias=0.0, checker=checker)
        assert np.all(q <= joint_limits[:, 1])
        assert np.all(q >= joint_limits[:, 0])


def test_nearest_index():
    tree = [np.zeros(6), np.ones(6), np.full(6, 2)]
    q_rand = np.ones(6) * 1.1
    idx = nearest_index(tree, q_rand)
    assert idx == 1


def test_steer_step_size():
    joint_limits = np.array([[-1, 1]] * 6)
    q_near = np.zeros(6)
    q_rand = np.ones(6)
    weights = np.ones(6)
    step_size = 0.1
    q_new = steer(q_near, q_rand, step_size, joint_limits, weights)
    dist = joint_metric(q_near, q_new, weights)
    assert dist <= step_size + 1e-8  # allow small numerical error


def test_steer_respects_limits():
    joint_limits = np.array([[-1, 1]] * 6)
    q_near = np.zeros(6)
    q_rand = np.array([2, 2, 2, 2, 2, 2])
    step_size = 10.0
    q_new = steer(q_near, q_rand, step_size, joint_limits)
    assert np.all(q_new <= joint_limits[:, 1])
    assert np.all(q_new >= joint_limits[:, 0])
