from dataclasses import dataclass
import math
import numpy as np
import matplotlib.pyplot as plt

@dataclass
class DHParameter:
    a: float
    alpha: float
    d: float
    theta: float

    def __post_init__(self):
        # Convert alpha and theta to radians if they look like degrees
        if abs(self.alpha) > 2 * math.pi:
            self.alpha = math.radians(self.alpha)
        if abs(self.theta) > 2 * math.pi:
            self.theta = math.radians(self.theta)

    def transformation_matrix(self):
        ca = np.cos(self.alpha)
        sa = np.sin(self.alpha)
        ct = np.cos(self.theta)
        st = np.sin(self.theta)
        return np.array([
            [ct, -st * ca,  st * sa, self.a * ct],
            [st,  ct * ca, -ct * sa, self.a * st],
            [0,       sa,      ca,      self.d],
            [0,        0,       0,      1]
        ])

@dataclass
class JointLimits:
    min_angle: float
    max_angle: float

    def is_within_limits(self, angle: float) -> bool:
        """Check if the given angle is within joint limits."""
        return self.min_angle <= angle <= self.max_angle

class RobotArm:
    def __init__(self, dh_params, joint_limits):
        if len(dh_params) != 6:
            raise ValueError("Robot arm requires exactly 6 DH parameters.")
        if len(joint_limits) != 6:
            raise ValueError("Robot arm requires exactly 6 joint limits.")
        self.dh_params = dh_params
        self.joint_limits = joint_limits
        self.current_joint_angles = [param.theta for param in dh_params]

    def set_joint_angles(self, angles):
        """
        Set new joint angles for the robot arm, checking joint limits.
        Args:
            angles (list or array): List of 6 joint angles (radians).
        Raises:
            ValueError: If any angle is out of limits.
        """
        if len(angles) != 6:
            raise ValueError("Exactly 6 joint angles required.")
        for i, (angle, limit) in enumerate(zip(angles, self.joint_limits)):
            if not limit.is_within_limits(angle):
                raise ValueError(f"Joint {i} angle {angle} out of limits ({limit.min_angle}, {limit.max_angle})")
            self.dh_params[i].theta = angle
        self.current_joint_angles = list(angles)

    def forward_kinematics(self):
        """
        Computes the forward kinematics for the robot arm.
        Returns:
            end_effector_pose (np.ndarray): 4x4 transformation matrix of the end-effector.
            transforms (list): List of 4x4 transformation matrices for each joint.
        """
        transforms = []
        T = np.eye(4)
        for param in self.dh_params:
            A = param.transformation_matrix()
            T = T @ A
            transforms.append(T.copy())
        end_effector_pose = transforms[-1] if transforms else np.eye(4)
        return end_effector_pose, transforms

    def visualize(self):
        """
        Visualizes the robot arm in 3D using matplotlib.
        """
        _, transforms = self.forward_kinematics()
        xs, ys, zs = [0], [0], [0]  # Start at origin

        for T in transforms:
            pos = T[:3, 3]
            xs.append(pos[0])
            ys.append(pos[1])
            zs.append(pos[2])

        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(xs, ys, zs, '-o', label='Robot Arm')
        ax.scatter(xs, ys, zs, c='r', s=50, label='Joints')
        # Indicate the base with a distinct marker
        ax.scatter([0], [0], [0], c='b', s=100, marker='^', label='Base')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('6-DOF Robot Arm Visualization')
        ax.legend()
        plt.show()

