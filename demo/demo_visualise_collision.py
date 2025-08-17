import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import matplotlib.pyplot as plt
from src.collision_free_planning.obstacles import Sphere, make_sphere
from src.collision_free_planning.joint_segments_creator import joint_positions
from src.robot_arm import RobotArm, DHParameter, JointLimits


def plot_sphere(ax, sphere: Sphere, color="r", alpha=0.3):
    u, v = np.mgrid[0 : 2 * np.pi : 20j, 0 : np.pi : 10j]
    x = sphere.center[0] + sphere.radius * np.cos(u) * np.sin(v)
    y = sphere.center[1] + sphere.radius * np.sin(u) * np.sin(v)
    z = sphere.center[2] + sphere.radius * np.cos(v)
    ax.plot_surface(x, y, z, color=color, alpha=alpha, linewidth=0)


def plot_configuration(ax, q, robot: RobotArm, color="b", label=None):
    positions = joint_positions(q, robot)
    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]
    zs = [p[2] for p in positions]
    ax.plot(xs, ys, zs, marker="o", color=color, label=label)
    ax.scatter(xs, ys, zs, color=color)


def visualize_configs(q1, q2, robot: RobotArm, spheres: list[Sphere]):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    # Plot obstacles
    for sphere in spheres:
        plot_sphere(ax, sphere)
    # Plot both configurations
    plot_configuration(ax, q1, robot, color="b", label="Config 1")
    plot_configuration(ax, q2, robot, color="g", label="Config 2")
    ax.legend()
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    # Set equal aspect ratio for all axes
    all_points = []
    for sphere in spheres:
        all_points.append(sphere.center + sphere.radius)
        all_points.append(sphere.center - sphere.radius)
    positions1 = joint_positions(q1, robot)
    positions2 = joint_positions(q2, robot)
    all_points.extend(positions1)
    all_points.extend(positions2)
    all_points = np.array(all_points)
    x_limits = [np.min(all_points[:, 0]), np.max(all_points[:, 0])]
    y_limits = [np.min(all_points[:, 1]), np.max(all_points[:, 1])]
    z_limits = [np.min(all_points[:, 2]), np.max(all_points[:, 2])]
    ax.set_xlim(x_limits)
    ax.set_ylim(y_limits)
    ax.set_zlim(z_limits)
    ax.set_box_aspect(
        [
            x_limits[1] - x_limits[0],
            y_limits[1] - y_limits[0],
            z_limits[1] - z_limits[0],
        ]
    )
    plt.show()


if __name__ == "__main__":
    robot = RobotArm(
        [DHParameter(a=0.1, alpha=0, d=0, theta=0) for _ in range(6)],
        [JointLimits(min_angle=-np.pi, max_angle=np.pi) for _ in range(6)],
    )
    spheres = [make_sphere([0.3, 0.5, 0], 0.1)]
    q1 = np.array([0, 0, 0, 0, 0, 0])
    q2 = np.array([np.pi / 2, 0, 0, 0, 0, 0])
    visualize_configs(q1, q2, robot, spheres)
