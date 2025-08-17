import numpy as np
from typing import List, Optional
from src.collision_free_planning.collision import CollisionChecker
from src.collision_free_planning.planning_utils import (
    PlanResult,
    joint_metric,
    sample_config,
    nearest_index,
    steer,
)
from src.collision_free_planning.rrt_planner.rrt_config_loader import RRTConfig
from src.collision_free_planning.base_planner import PlannerBase

import matplotlib.pyplot as plt
from matplotlib import animation


class RRTPlanner(PlannerBase):
    def __init__(
        self,
        checker: CollisionChecker,
        cfg: RRTConfig,
        weights: Optional[np.ndarray] = None,
    ):
        """
        Args:
            checker (CollisionChecker): Collision checker object.
            cfg (RRTConfig): RRT configuration parameters.
            weights (Optional[np.ndarray]): Optional joint weights for metric.
        """
        self.checker = checker
        self.cfg = cfg
        self.weights = weights
        self.joint_limits = checker.robot.joint_limits_array
        self.rng = np.random.default_rng(cfg.rng_seed)
        self.nodes: List[np.ndarray] = []
        self.parents: List[int] = []

    def extract_path(self, goal_idx: int) -> List[np.ndarray]:
        """
        Backtrack from goal_idx to start using parents, return reversed path.
        """
        path = []
        idx = goal_idx
        while idx != -1:
            path.append(self.nodes[idx])
            idx = self.parents[idx]
        return path[::-1]

    def plan(self, q_start: np.ndarray, q_goal: np.ndarray) -> PlanResult:
        """
        Run RRT planning from q_start to q_goal.
        """
        result = PlanResult(
            success=False,
            path=[],
            iters=0,
            status_message="",
            best_idx=0,
            best_dist=float("inf"),
        )

        # Validate start/goal
        if not self.checker.is_configuration_free(q_start):
            print("Warning: q_start is in collision!")
        if not self.checker.is_configuration_free(q_goal):
            print("Warning: q_goal is in collision!")

        self.nodes = [q_start.copy()]
        self.parents = [-1]
        best_idx = 0
        best_dist = joint_metric(q_start, q_goal, self.weights)

        for iters in range(self.cfg.max_iters):
            q_rand = sample_config(
                self.rng,
                self.joint_limits,
                q_goal,
                self.cfg.goal_bias,
                self.checker,
                self.cfg.max_sampling_attempts,
            )
            i_near = nearest_index(self.nodes, q_rand, self.weights)
            q_near = self.nodes[i_near]
            q_new = steer(
                q_near, q_rand, self.cfg.step_size, self.joint_limits, self.weights
            )
            if self.checker.is_edge_free(q_near, q_new, self.cfg.edge_resolution):
                self.nodes.append(q_new)
                self.parents.append(i_near)
                dist_to_goal = joint_metric(q_new, q_goal, self.weights)
                if dist_to_goal < best_dist:
                    best_dist = dist_to_goal
                    best_idx = len(self.nodes) - 1
                if (
                    dist_to_goal <= self.cfg.goal_tolerance
                    and self.checker.is_edge_free(
                        q_new, q_goal, self.cfg.edge_resolution
                    )
                ):
                    self.nodes.append(q_goal.copy())
                    self.parents.append(len(self.nodes) - 2)
                    path = self.extract_path(len(self.nodes) - 1)
                    result.success = True
                    result.path = path
                    result.iters = iters + 1
                    result.status_message = "goal reached"
                    result.best_idx = len(self.nodes) - 1
                    result.best_dist = dist_to_goal
                    return result
        # Failure: return best found
        path = self.extract_path(best_idx)
        result.success = False
        result.path = path
        result.iters = self.cfg.max_iters
        result.status_message = "max_iters exceeded"
        result.best_idx = best_idx
        result.best_dist = best_dist
        return result

    def visualise(self, interval: int = 100) -> None:
        """
        Visualize the planned path using the robot's animate_motion function and plot obstacles.
        Args:
            interval (int): Animation frame interval in ms.
        """

        if not self.nodes or not self.parents:
            print("No path to visualize. Run plan() first.")
            return

        path = self.extract_path(len(self.nodes) - 1)
        joint_angle_sequences = [np.array(q) for q in path]
        robot = self.checker.robot
        spheres = self.checker.spheres

        r = robot.approx_workspace_radius
        margin = 0.2
        lim = r + margin

        fig = plt.figure(figsize=(16, 10))
        ax = fig.add_subplot(111, projection="3d")

        def plot_sphere(ax, sphere, color="r", alpha=0.3):
            u, v = np.mgrid[0 : 2 * np.pi : 20j, 0 : np.pi : 10j]
            x = sphere.center[0] + sphere.radius * np.cos(u) * np.sin(v)
            y = sphere.center[1] + sphere.radius * np.sin(u) * np.sin(v)
            z = sphere.center[2] + sphere.radius * np.cos(v)
            ax.plot_surface(x, y, z, color=color, alpha=alpha, linewidth=0)

        def update(frame):
            ax.cla()
            robot.set_joint_angles(joint_angle_sequences[frame])
            _, transforms = robot.forward_kinematics()
            xs, ys, zs = [0], [0], [0]
            for T in transforms:
                pos = T[:3, 3]
                xs.append(pos[0])
                ys.append(pos[1])
                zs.append(pos[2])
            ax.plot(xs, ys, zs, "-o", label="Robot Arm")
            ax.scatter(xs, ys, zs, c="r", s=50, label="Joints")
            ax.scatter([0], [0], [0], c="b", s=100, marker="^", label="Base")

            # Draw obstacles
            if spheres:
                for sphere in spheres:
                    plot_sphere(ax, sphere)

            # Draw end-effector axes
            ee_pose = robot.get_end_effector_pose()
            ee_pos = ee_pose[:3, 3]
            ee_rot = ee_pose[:3, :3]
            axis_length = 0.3
            ax.quiver(
                ee_pos[0],
                ee_pos[1],
                ee_pos[2],
                ee_rot[0, 0],
                ee_rot[1, 0],
                ee_rot[2, 0],
                length=axis_length,
                color="r",
            )
            ax.quiver(
                ee_pos[0],
                ee_pos[1],
                ee_pos[2],
                ee_rot[0, 1],
                ee_rot[1, 1],
                ee_rot[2, 1],
                length=axis_length,
                color="g",
            )
            ax.quiver(
                ee_pos[0],
                ee_pos[1],
                ee_pos[2],
                ee_rot[0, 2],
                ee_rot[1, 2],
                ee_rot[2, 2],
                length=axis_length,
                color="b",
            )
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")
            ax.set_title("6-DOF Robot Arm Animation with Obstacles")
            ax.legend(loc="upper left")
            ax.set_xlim([-lim, lim])
            ax.set_ylim([-lim, lim])
            ax.set_zlim([-lim, lim])
            ax.set_box_aspect([1, 1, 1])

        ani = animation.FuncAnimation(
            fig,
            update,
            frames=len(joint_angle_sequences),
            interval=interval,
            repeat=False,
        )
        plt.show()
