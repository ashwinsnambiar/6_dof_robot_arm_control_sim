import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from src.robot_arm_config_loader import load_robot_arm_from_yaml

def main():
    # Load robot from YAML config
    robot = load_robot_arm_from_yaml('config/robot_arm.yaml')

    # Visualize default pose
    print("Visualizing default pose...")
    robot.visualize()

    # Set new joint angles (example: all joints at 45 degrees)
    new_angles_deg = [45, 30, -45, 60, -30, 90]
    new_angles_rad = np.deg2rad(new_angles_deg)
    robot.set_joint_angles(new_angles_rad)

    print("Visualizing pose with new joint angles:", new_angles_deg)
    robot.visualize()

    # Set another pose (example: all joints at zero)
    robot.set_joint_angles([0.0] * 6)

    print("Visualizing zero pose...")
    robot.visualize()

if __name__ == "__main__":
    main()
