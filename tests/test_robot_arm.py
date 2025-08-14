import numpy as np
from src.robot_arm import DHParameter, JointLimits, RobotArm
import pytest

def test_dh_transformation_matrix():
    dh = DHParameter(a=1, alpha=0, d=0, theta=0)
    expected = np.array([
        [1, 0, 0, 1],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])
    np.testing.assert_array_almost_equal(dh.transformation_matrix(), expected)

def test_forward_kinematics_6dof():
    # 6-DOF arm with all joint angles zero, simple DH parameters
    dh_params = [
        DHParameter(a=0.5, alpha=0,    d=0.2, theta=0),
        DHParameter(a=0.3, alpha=0,    d=0,   theta=0),
        DHParameter(a=0.2, alpha=0,    d=0,   theta=0),
        DHParameter(a=0.1, alpha=0,    d=0,   theta=0),
        DHParameter(a=0.1, alpha=0,    d=0,   theta=0),
        DHParameter(a=0.1, alpha=0,    d=0,   theta=0)
    ]
    joint_limits = [JointLimits(-np.pi, np.pi) for _ in range(6)]
    robot = RobotArm(dh_params, joint_limits)
    end_effector_pose, transforms = robot.forward_kinematics()
    # Expected position: sum of a values on x-axis, d values on z-axis
    expected_position = np.array([
        sum([p.a for p in dh_params]),
        0,
        dh_params[0].d + dh_params[1].d + dh_params[2].d
    ])
    np.testing.assert_array_almost_equal(end_effector_pose[:3, 3], expected_position)

def test_forward_kinematics_identity_pose():
    # All joint angles zero, all alpha zero, all d zero with a=1
    dh_params = [
        DHParameter(a=1, alpha=0, d=0, theta=0) for _ in range(6)
    ]
    joint_limits = [JointLimits(-np.pi, np.pi) for _ in range(6)]
    robot = RobotArm(dh_params, joint_limits)
    end_effector_pose, _ = robot.forward_kinematics()
    # End effector should be at (6, 0, 0)
    expected_position = np.array([6, 0, 0])
    np.testing.assert_array_almost_equal(end_effector_pose[:3, 3], expected_position)

def test_forward_kinematics_extreme_angles():
    # Set all joints to their maximum limits
    dh_params = [
        DHParameter(a=1, alpha=0, d=0, theta=0) for _ in range(6)
    ]
    joint_limits = [JointLimits(-np.pi, np.pi) for _ in range(6)]
    robot = RobotArm(dh_params, joint_limits)
    max_angles = [limit.max_angle for limit in joint_limits]
    robot.set_joint_angles(max_angles)
    # The pose should be valid and not raise errors
    end_effector_pose, _ = robot.forward_kinematics()
    assert end_effector_pose.shape == (4, 4)

def test_set_joint_angles_out_of_limits():
    dh_params = [
        DHParameter(a=1, alpha=0, d=0, theta=0) for _ in range(6)
    ]
    joint_limits = [JointLimits(-1, 1) for _ in range(6)]
    robot = RobotArm(dh_params, joint_limits)
    # Set one joint out of limits
    bad_angles = [0, 0, 0, 0, 0, 2]
    with pytest.raises(ValueError):
        robot.set_joint_angles(bad_angles)

def test_forward_kinematics_with_nonzero_alpha():
    # Test with nonzero alpha (rotation about x)
    dh_params = [
        DHParameter(a=1, alpha=90, d=0, theta=0),
        DHParameter(a=1, alpha=0, d=0, theta=0),
        DHParameter(a=1, alpha=0, d=0, theta=0),
        DHParameter(a=1, alpha=0, d=0, theta=0),
        DHParameter(a=1, alpha=0, d=0, theta=0),
        DHParameter(a=1, alpha=0, d=0, theta=0)
    ]
    joint_limits = [JointLimits(-np.pi, np.pi) for _ in range(6)]
    robot = RobotArm(dh_params, joint_limits)
    end_effector_pose, _ = robot.forward_kinematics()
    # Just check the output shape and that the pose is finite
    assert end_effector_pose.shape == (4, 4)
    assert np.all(np.isfinite(end_effector_pose))

def test_forward_kinematics_all_negative_a():
    # All links in negative x direction
    dh_params = [
        DHParameter(a=-1, alpha=0, d=0, theta=0) for _ in range(6)
    ]
    joint_limits = [JointLimits(-np.pi, np.pi) for _ in range(6)]
    robot = RobotArm(dh_params, joint_limits)
    end_effector_pose, _ = robot.forward_kinematics()
    expected_position = np.array([-6, 0, 0])
    np.testing.assert_array_almost_equal(end_effector_pose[:3, 3], expected_position)