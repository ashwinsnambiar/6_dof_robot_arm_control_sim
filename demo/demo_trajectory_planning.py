import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from src.robot_arm_config_loader import load_robot_arm_from_yaml
from src.trajectory_planner import TrajectoryPlanner
from src.inverse_kinematics_solver import InverseKinematicsSolver

def main():
    """
    Demo: Animate the robot arm moving from a start pose to a target pose using TrajectoryPlanner.
    """
    print("Starting 6-DOF robot arm trajectory planning demo...")

    robot = load_robot_arm_from_yaml('config/robot_arm.yaml')
    ik_solver = InverseKinematicsSolver(robot)

    start_pose = np.array([0.4521, 0.15005, 0.4318, 0.0, 0.0, 0.0])
    # corresponds to joint angles: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    end_pose = np.array([0.1639, 0.44727, 0.4318, 0.0, 0.0, 1.54])
    # corresponds to joint angles: [1.54, 0.0, 0.0, 0.0, 0.0, 0.0]

    print("Planning Cartesian trajectory...")
    planner = TrajectoryPlanner(steps=10)
    cartesian_trajectory = planner.plan_cartesian_space_trajectory(
        start_pose,
        end_pose,
        ik_solver,
        num_solutions=1
    )

    print("Animating robot motion...")
    robot.animate_motion(cartesian_trajectory, interval=100)

if __name__ == "__main__":
    main()
