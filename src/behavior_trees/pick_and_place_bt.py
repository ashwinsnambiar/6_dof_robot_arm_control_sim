import py_trees
from py_trees.common import Status
import numpy as np
from src.robot_arm import RobotArm
from src.gripper import Gripper
from src.collision_free_planning.base_planner import PlannerBase
from src.inverse_kinematics.base_ik_solver import IKSolverBase

class MoveToPose(py_trees.behaviour.Behaviour):
    def __init__(
        self,
        name: str,
        target_pose: np.ndarray,
        robot: RobotArm,
        planner: PlannerBase,
        ik_solver: IKSolverBase
    ) -> None:
        super().__init__(name)
        self.target_pose = target_pose
        self.robot = robot
        self.planner = planner
        self.ik_solver = ik_solver

    def update(self) -> Status:
        # Get current joint configuration
        q_start = self.robot.get_current_joint_angles()
        print(f"[MoveToPose] Start joints: {q_start}")
        # Compute goal joint configuration using IK
        q_goal = self.ik_solver.solve(self.target_pose)
        print(f"[MoveToPose] Goal joints: {q_goal}")
        if q_goal is None:
            self.feedback_message = "IK failed for target pose."
            return Status.FAILURE
        # Plan path
        result = self.planner.plan(q_start, q_goal)
        print(f"[MoveToPose] Plan result: success={result.success}, path={result.path}")
        if result.success:
            # Simulate trajectory execution
            print(f"[MoveToPose] Simulating execution of trajectory: {result.path}")
            self.planner.visualise(interval=100)
            self.feedback_message = "Moved to target pose."
            return Status.SUCCESS
        else:
            # Try closest configuration found
            if result.path:
                print(f"[MoveToPose] Simulating execution of closest trajectory: {result.path}")
                self.planner.visualise(interval=100)
                self.feedback_message = "Moved to closest reachable pose."
                return Status.SUCCESS
            self.feedback_message = "Motion planning failed."
            return Status.FAILURE

class PickObject(py_trees.behaviour.Behaviour):
    def __init__(self, name: str, gripper: Gripper) -> None:
        super().__init__(name)
        self.gripper = gripper

    def update(self) -> Status:
        # Simulate gripper closing
        self.gripper.close()
        self.feedback_message = "Object picked."
        return Status.SUCCESS

class PlaceObject(py_trees.behaviour.Behaviour):
    def __init__(self, name: str, gripper: Gripper) -> None:
        super().__init__(name)
        self.gripper = gripper

    def update(self) -> Status:
        # Simulate gripper opening
        self.gripper.open()
        self.feedback_message = "Object placed."
        return Status.SUCCESS