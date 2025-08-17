import numpy as np
from src.robot_arm import DHParameter, JointLimits, RobotArm
from src.collision_free_planning.joint_segments_creator import (
    joint_positions,
    link_segments,
)

DUMMY_ROBOT = RobotArm(
    [DHParameter(a=10, alpha=0, d=0, theta=0) for _ in range(6)],
    [JointLimits(min_angle=-np.pi, max_angle=np.pi) for _ in range(6)],
)


def test_joint_positions_and_link_segments():
    robot = DUMMY_ROBOT
    q = np.zeros(6)
    positions = joint_positions(q, robot)
    assert len(positions) == 7
    for p in positions:
        assert isinstance(p, np.ndarray)
        assert p.shape == (3,)
    segments = link_segments(q, robot)
    assert len(segments) == 6
    for i, seg in enumerate(segments):
        assert isinstance(seg, tuple)
        assert len(seg) == 2
        assert all(isinstance(pt, np.ndarray) and pt.shape == (3,) for pt in seg)
        # Check that segment endpoints match adjacent joint positions
        np.testing.assert_array_equal(seg[0], positions[i])
        np.testing.assert_array_equal(seg[1], positions[i + 1])
