import numpy as np
from src.trajectory_planner import TrajectoryPlanner


class DummyIKSolver:
    def solve_multiple(self, target_pose, num_solutions=5):
        # Return num_solutions dummy joint solutions (just use the translation part for testing)
        pos = target_pose[:3, 3]
        # Each solution is a list of 6 values, slightly varied
        return [list(pos) + [i, i + 1, i + 2][:3] for i in range(num_solutions)]

    def select_optimal_solution(self, solutions, current_angles=None):
        # For testing, just return the first solution
        return solutions[0]


def test_interpolate_linear_position():
    planner = TrajectoryPlanner(steps=5)
    start = [0, 0, 0, 0, 0, 0]
    end = [1, 2, 3, 0, 0, 0]
    traj = planner.interpolate(start, end)
    positions = np.array([p[:3] for p in traj])
    np.testing.assert_allclose(positions[0], [0, 0, 0])
    np.testing.assert_allclose(positions[-1], [1, 2, 3])
    # Should be evenly spaced
    diffs = np.diff(positions, axis=0)
    assert np.allclose(diffs, diffs[0])


def test_interpolate_slerp_orientation():
    planner = TrajectoryPlanner(steps=4)
    start = [0, 0, 0, 0, 0, 0]
    end = [0, 0, 0, 0, 0, np.pi / 2]
    traj = planner.interpolate(start, end)
    np.testing.assert_allclose(traj[0][3:], [0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(traj[-1][3:], [0, 0, np.pi / 2], atol=1e-6)
    assert 0 < traj[2][5] < np.pi / 2


def test_plan_cartesian_space_trajectory_length_and_shape():
    planner = TrajectoryPlanner(steps=7)
    start = [0, 0, 0, 0, 0, 0]
    end = [1, 1, 1, 0.1, 0.2, 0.3]
    ik_solver = DummyIKSolver()
    joint_traj = planner.plan_cartesian_space_trajectory(start, end, ik_solver)
    assert len(joint_traj) == 7
    for angles in joint_traj:
        assert len(angles) == 6


def test_interpolate_handles_nonzero_orientation():
    planner = TrajectoryPlanner(steps=3)
    start = [0, 0, 0, np.pi / 4, np.pi / 4, np.pi / 4]
    end = [0, 0, 0, -np.pi / 4, -np.pi / 4, -np.pi / 4]
    traj = planner.interpolate(start, end)
    # Check that orientation changes smoothly
    assert traj[0][3] > traj[1][3] > traj[2][3]
    assert traj[0][4] > traj[1][4] > traj[2][4]
    assert traj[0][5] > traj[1][5] > traj[2][5]
