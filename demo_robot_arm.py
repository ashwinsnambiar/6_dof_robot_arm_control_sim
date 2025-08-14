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
    new_angles_rad = [np.deg2rad(angle) for angle in new_angles_deg]
    for param, angle in zip(robot.dh_params, new_angles_rad):
        param.theta = angle

    print("Visualizing pose with new joint angles:", new_angles_deg)
    robot.visualize()

    # Set another pose (example: all joints at zero)
    for param in robot.dh_params:
        param.theta = 0.0

    print("Visualizing zero pose...")
    robot.visualize()

if __name__ == "__main__":
    main()