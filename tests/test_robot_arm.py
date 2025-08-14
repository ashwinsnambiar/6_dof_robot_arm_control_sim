import numpy as np
from src.robot_arm import DHParameter, JointLimits, RobotArm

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