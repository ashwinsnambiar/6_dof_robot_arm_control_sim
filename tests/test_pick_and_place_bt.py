import py_trees
from src.behavior_trees.pick_and_place_bt import MoveToPose, PickObject, PlaceObject
from src.gripper import Gripper


class DummyRobot:
    def get_current_joint_angles(self):
        return [0, 0, 0, 0, 0, 0]

    def execute_trajectory(self, path):
        pass


class DummyIKSolver:
    def solve(self, pose):
        return [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]


class DummyPlanner:
    def plan(self, q_start, q_goal):
        class Result:
            def __init__(self):
                self.success = True
                self.path = [q_start, q_goal]

        return Result()

    def visualise(self, interval=100):
        print(f"Visualising path with interval {interval}ms")


def test_pick_and_place_tree():
    robot = DummyRobot()
    planner = DummyPlanner()
    ik_solver = DummyIKSolver()
    gripper = Gripper()
    pick_pose = "pick_pose"
    place_pose = "place_pose"

    move_to_pick = MoveToPose("MoveToPick", pick_pose, robot, planner, ik_solver)
    pick_object = PickObject("PickObject", gripper)
    move_to_place = MoveToPose("MoveToPlace", place_pose, robot, planner, ik_solver)
    place_object = PlaceObject("PlaceObject", gripper)

    root = py_trees.composites.Sequence(name="PickAndPlaceSequence", memory=False)
    root.add_children([move_to_pick, pick_object, move_to_place, place_object])
    behaviour_tree = py_trees.trees.BehaviourTree(root)

    # Tick until finished
    for _ in range(10):
        behaviour_tree.tick()
        if root.status in [
            py_trees.common.Status.SUCCESS,
            py_trees.common.Status.FAILURE,
        ]:
            break

    assert root.status == py_trees.common.Status.SUCCESS
