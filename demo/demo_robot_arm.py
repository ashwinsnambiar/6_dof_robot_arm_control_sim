import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from src.robot_arm_config_loader import load_robot_arm_from_yaml


def interactive_fk(robot):
    # Prepare joint limits string
    joint_limits_str = " | ".join(
        [
            f"J{i+1}: [{np.rad2deg(limit.min_angle):.1f}, {np.rad2deg(limit.max_angle):.1f}]"
            for i, limit in enumerate(robot.joint_limits)
        ]
    )
    print("Joint limits (degrees):")
    print(joint_limits_str)
    while True:
        print("Enter 6 joint angles in degrees, separated by spaces.")
        print("Limits:", joint_limits_str)
        user_input = input("Angles (deg): ")
        try:
            angles_deg = [float(x) for x in user_input.strip().split()]
            if len(angles_deg) != 6:
                print("Please enter exactly 6 angles.")
                continue
            angles_rad = np.deg2rad(angles_deg)
            robot.set_joint_angles(angles_rad)
            robot.visualize()
            robot.print_pos_and_rpy()
        except Exception as e:
            print(f"Error: {e}. Please enter valid numbers.")
        again = input("Try another angles? (y/n): ").strip().lower()
        if again not in ["y", "yes"]:
            print("Exiting interactive FK.")
            break


def main():
    # Load robot from YAML config
    robot = load_robot_arm_from_yaml("config/robot_arm.yaml")

    # Visualize default pose
    print("Visualizing default pose...")
    robot.visualize()

    # Set new joint angles (example: all joints at 45 degrees)
    new_angles_deg = [45, 30, -45, 60, -30, 90]
    new_angles_rad = np.deg2rad(new_angles_deg)
    robot.set_joint_angles(new_angles_rad)

    print("Visualizing pose with new joint angles:", new_angles_deg)
    robot.visualize()

    # Interactive FK
    interactive_fk(robot)


if __name__ == "__main__":
    main()
