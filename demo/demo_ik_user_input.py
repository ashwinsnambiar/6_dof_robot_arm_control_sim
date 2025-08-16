import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from scipy.spatial.transform import Rotation
from src.robot_arm import DHParameter, JointLimits, RobotArm
from src.inverse_kinematics_solver import InverseKinematicsSolver

def make_robot():
    dh_params = [
        DHParameter(a=0, alpha=np.deg2rad(-90), d=1, theta=0),
        DHParameter(a=1, alpha=0, d=0, theta=0),
        DHParameter(a=1, alpha=0, d=0, theta=0),
        DHParameter(a=0, alpha=np.deg2rad(-90), d=1, theta=0),
        DHParameter(a=0, alpha=np.deg2rad(90), d=0, theta=0),
        DHParameter(a=0, alpha=0, d=0, theta=0),
    ]
    joint_limits = [JointLimits(-np.pi, np.pi) for _ in range(6)]
    return RobotArm(dh_params, joint_limits)

def get_user_pose():
    print("Enter desired Cartesian position and orientation (roll, pitch, yaw in degrees):")
    x = float(input("x: "))
    y = float(input("y: "))
    z = float(input("z: "))
    roll = float(input("roll (deg): "))
    pitch = float(input("pitch (deg): "))
    yaw = float(input("yaw (deg): "))
    rot = Rotation.from_euler('xyz', [roll, pitch, yaw], degrees=True)
    pose = np.eye(4)
    pose[:3, :3] = rot.as_matrix()
    pose[:3, 3] = [x, y, z]
    return pose

def main():
    robot = make_robot()
    solver = InverseKinematicsSolver(robot)
    print("Current end-effector position and orientation:")
    robot.print_pos_and_rpy()
    robot.visualize()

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

if __name__ == "__main__":
    main()
