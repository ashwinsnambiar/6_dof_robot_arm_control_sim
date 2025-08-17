import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from src.robot_arm_config_loader import load_robot_arm_from_yaml
from src.trajectory_planner import TrajectoryPlanner
from src.inverse_kinematics.dls_ik_solver import DampedLeastSquaresIKSolver
from src.inverse_kinematics.ik_config_loader import load_ik_config_from_yaml


def get_cartesian_pose(prompt_text):
    print(
        f"Enter {prompt_text} Cartesian position (x, y, z) and orientation (roll, pitch, yaw in degrees):"
    )
    x = float(input("  x: "))
    y = float(input("  y: "))
    z = float(input("  z: "))
    roll = float(input("  roll (deg): "))
    pitch = float(input("  pitch (deg): "))
    yaw = float(input("  yaw (deg): "))
    return np.array([x, y, z, roll, pitch, yaw])


def main():
    """
    Demo: Animate the robot arm moving from a start pose to a target pose using TrajectoryPlanner.
    """
    print("Starting 6-DOF robot arm trajectory planning demo...")

    robot = load_robot_arm_from_yaml("config/robot_arm.yaml")
    ik_config = load_ik_config_from_yaml("config/ik_config.yaml")
    ik_solver = DampedLeastSquaresIKSolver(robot, ik_config=ik_config)
    planner = TrajectoryPlanner(steps=10)

    while True:
        start_pose = get_cartesian_pose("START")
        end_pose = get_cartesian_pose("GOAL")

        print("Planning Cartesian trajectory...")
        try:
            cartesian_trajectory = planner.plan_cartesian_space_trajectory(
                start_pose, end_pose, ik_solver, num_solutions=1
            )
            print("Animating robot motion...")
            robot.animate_motion(cartesian_trajectory, interval=100)
        except RuntimeError as e:
            print(f"Error: {e}")
            again = input("No IK solution found. Try again? (y/n): ").strip().lower()
            if again not in ["y", "yes"]:
                print("Exiting trajectory planning demo.")
                break
            else:
                continue

        again = input("Plan another trajectory? (y/n): ").strip().lower()
        if again not in ["y", "yes"]:
            print("Exiting trajectory planning demo.")
            break


if __name__ == "__main__":
    main()
