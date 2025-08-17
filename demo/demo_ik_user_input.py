import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from scipy.spatial.transform import Rotation
from src.inverse_kinematics.dls_ik_solver import DampedLeastSquaresIKSolver
from src.inverse_kinematics.ik_config_loader import load_ik_config_from_yaml
from src.robot_arm_config_loader import load_robot_arm_from_yaml


def get_user_pose():
    print(
        "Enter desired Cartesian position and orientation (roll, pitch, yaw in degrees):"
    )
    x = float(input("x: "))
    y = float(input("y: "))
    z = float(input("z: "))
    roll = float(input("roll (deg): "))
    pitch = float(input("pitch (deg): "))
    yaw = float(input("yaw (deg): "))
    rot = Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=True)
    pose = np.eye(4)
    pose[:3, :3] = rot.as_matrix()
    pose[:3, 3] = [x, y, z]
    return pose


def main():
    robot = load_robot_arm_from_yaml("config/robot_arm.yaml")
    ik_config = load_ik_config_from_yaml("config/ik_config.yaml")
    solver = DampedLeastSquaresIKSolver(robot, ik_config=ik_config)
    print("Current end-effector position and orientation:")
    robot.print_pos_and_rpy()
    robot.visualize()

    while True:
        print("\n--- IK User Input ---")
        target_pose = get_user_pose()
        # Try to solve IK
        try:
            angles = solver.solve(target_pose)
            robot.set_joint_angles(angles)
            print("\nIK solution found!")
            print("Joint angles (deg):", np.rad2deg(angles))
            print("New end-effector position and orientation:")
            robot.print_pos_and_rpy()
            robot.visualize()
        except (RuntimeError, ValueError) as e:
            print("\nTarget pose is unreachable or violates joint limits.")
            print("Error:", e)
        again = input("Try another pose? (y/n): ").strip().lower()
        if again not in ["y", "yes"]:
            print("Exiting interactive IK.")
            break


if __name__ == "__main__":
    main()
