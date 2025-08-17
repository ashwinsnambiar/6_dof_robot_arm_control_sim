import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from scipy.spatial.transform import Rotation
from src.behavior_trees.pick_and_place_bt import MoveToPose, PickObject, PlaceObject
from src.collision_free_planning.rrt_planner.rrt_planner import RRTPlanner
from src.collision_free_planning.collision import CollisionChecker
from src.collision_free_planning.rrt_planner.rrt_config_loader import (
    load_rrt_config_from_yaml,
)
from src.collision_free_planning.obstacles import make_sphere
from src.robot_arm_config_loader import load_robot_arm_from_yaml
from src.inverse_kinematics.dls_ik_solver import DampedLeastSquaresIKSolver
from src.inverse_kinematics.ik_config_loader import load_ik_config_from_yaml
from src.gripper import Gripper
import py_trees


def pose_from_list(lst):
    x, y, z, roll, pitch, yaw = lst
    rot = Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=True)
    pose = np.eye(4)
    pose[:3, :3] = rot.as_matrix()
    pose[:3, 3] = [x, y, z]
    return pose


def run_pick_and_place_demo():
    robot = load_robot_arm_from_yaml("config/robot_arm.yaml")
    cfg = load_rrt_config_from_yaml("config/rrt_config.yaml")
    ik_config = load_ik_config_from_yaml("config/ik_config.yaml")

    # Define obstacles
    spheres = [make_sphere([0.2, 0.2, 0.1], 0.08), make_sphere([0.3, -0.2, 0.2], 0.08)]

    # Create collision checker and planner
    checker = CollisionChecker(robot=robot, spheres=spheres, clearance=cfg.clearance)
    planner = RRTPlanner(checker, cfg)
    solver = DampedLeastSquaresIKSolver(robot, ik_config=ik_config)
    gripper = Gripper()

    # Sample pick and place poses
    pick_pose = pose_from_list([0.4, 0.2, 0.4, 0, 0, 0])
    place_pose = pose_from_list([0.2, 0.4, 0.4, 0, 0, 90])

    move_to_pick = MoveToPose("MoveToPick", pick_pose, robot, planner, solver)
    pick_object = PickObject("PickObject", gripper)
    move_to_place = MoveToPose("MoveToPlace", place_pose, robot, planner, solver)
    place_object = PlaceObject("PlaceObject", gripper)

    root = py_trees.composites.Sequence(name="PickAndPlaceSequence", memory=False)
    root.add_children([move_to_pick, pick_object, move_to_place, place_object])

    behaviour_tree = py_trees.trees.BehaviourTree(root)

    print("\nStarting Pick-and-Place Behavior Tree...")
    tick_count = 0
    while True:
        behaviour_tree.tick()
        tick_count += 1
        print(f"Tick {tick_count}:")
        for node in root.children:
            print(f"  {node.name}: {node.status}")
        if root.status in [
            py_trees.common.Status.SUCCESS,
            py_trees.common.Status.FAILURE,
        ]:
            print(f"Tree finished with status: {root.status}")
            break


if __name__ == "__main__":
    run_pick_and_place_demo()
