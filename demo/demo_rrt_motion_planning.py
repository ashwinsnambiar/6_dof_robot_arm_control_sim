import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from src.collision_free_planning.rrt_planner.rrt_planner import RRTPlanner
from src.collision_free_planning.collision import CollisionChecker
from src.collision_free_planning.rrt_planner.rrt_config_loader import (
    load_rrt_config_from_yaml,
)
from src.collision_free_planning.obstacles import make_sphere
from src.robot_arm_config_loader import load_robot_arm_from_yaml


def run_rrt_demo(replay=False):
    robot = load_robot_arm_from_yaml("config/robot_arm.yaml")
    cfg = load_rrt_config_from_yaml("config/rrt_config.yaml")

    # Define obstacles
    spheres = [make_sphere([0.2, 0.2, 0.1], 0.08), make_sphere([0.3, -0.2, 0.2], 0.08)]

    # Create collision checker and planner
    checker = CollisionChecker(robot=robot, spheres=spheres, clearance=cfg.clearance)
    planner = RRTPlanner(checker, cfg)

    # Sample random start and goal
    joint_limits = robot.joint_limits_array
    rng = np.random.default_rng(cfg.rng_seed)
    q_start = rng.uniform(joint_limits[:, 0], joint_limits[:, 1])
    q_goal = rng.uniform(joint_limits[:, 0], joint_limits[:, 1])

    print("Planning with RRT...")
    result = planner.plan(q_start, q_goal)
    if result.success:
        print(f"RRT succeeded in {result.iters} iterations.")
    else:
        print(f"RRT failed: {result.status_message}")
    print(f"Path length: {len(result.path)}")

    # Visualize the result, with replay option
    while True:
        planner.visualise(interval=100)
        if not replay:
            break
        ans = input("Replay animation? (y/n): ").strip().lower()
        if ans != "y":
            break


if __name__ == "__main__":
    # Set replay=True to enable replay prompt
    run_rrt_demo(replay=True)
