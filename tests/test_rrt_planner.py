import numpy as np
from src.collision_free_planning.rrt_planner.rrt_planner import RRTPlanner
from src.collision_free_planning.collision import CollisionChecker
from src.collision_free_planning.rrt_planner.rrt_config_loader import (
    load_rrt_config_from_yaml,
)
from src.robot_arm_config_loader import load_robot_arm_from_yaml

DUMMY_ROBOT = load_robot_arm_from_yaml("config/robot_arm.yaml")
RRT_CFG = load_rrt_config_from_yaml("config/rrt_config.yaml")


def test_rrt_planner_empty_scene():
    robot = DUMMY_ROBOT
    checker = CollisionChecker(robot=robot, spheres=[], clearance=RRT_CFG.clearance)
    planner = RRTPlanner(checker, RRT_CFG)
    # Random start and goal within joint limits
    joint_limits = robot.joint_limits_array
    rng = np.random.default_rng(RRT_CFG.rng_seed)
    q_start = rng.uniform(joint_limits[:, 0], joint_limits[:, 1])
    q_goal = rng.uniform(joint_limits[:, 0], joint_limits[:, 1])
    result = planner.plan(q_start, q_goal)
    assert result.success
    assert result.iters < 2000
    assert np.allclose(result.path[0], q_start)
    assert np.allclose(result.path[-1], q_goal)
    print(f"RRT solved in {result.iters} iterations.")
