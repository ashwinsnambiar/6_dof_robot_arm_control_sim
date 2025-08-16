import numpy as np
from src.collision_free_planning.collision import (
    segment_sphere_distance,
    links_vs_spheres,
    segment_segment_distance,
    self_collision,
    is_configuration_free,
    is_edge_free
)
from src.collision_free_planning.obstacles import make_sphere
from src.robot_arm import DHParameter, JointLimits, RobotArm

def make_dummy_robot():
    dh_params = [
        DHParameter(a=10, alpha=0, d=0, theta=0),
        DHParameter(a=10, alpha=0, d=0, theta=0),
        DHParameter(a=10, alpha=0, d=0, theta=0),
        DHParameter(a=10, alpha=0, d=0, theta=0),
        DHParameter(a=10, alpha=0, d=0, theta=0),
        DHParameter(a=10, alpha=0, d=0, theta=0),
    ]
    joint_limits = [JointLimits(min_angle=-np.pi, max_angle=np.pi) for _ in range(6)]
    return RobotArm(dh_params, joint_limits)

def test_segment_through_sphere_collision():
    A = np.array([0, 0, -2])
    B = np.array([0, 0, 2])
    sphere = make_sphere([0, 0, 0], 1.0)
    assert segment_sphere_distance(A, B, sphere.center, sphere.radius) < 0
    assert links_vs_spheres([(A, B)], [sphere], clearance=0.1)

def test_distant_segment_vs_sphere_no_collision():
    A = np.array([5, 5, 5])
    B = np.array([6, 5, 5])
    sphere = make_sphere([0, 0, 0], 1.0)
    assert segment_sphere_distance(A, B, sphere.center, sphere.radius) > 0.1
    assert not links_vs_spheres([(A, B)], [sphere], clearance=0.1)

def test_nonadjacent_segments_crossing_collision():
    C = np.array([-1, 0, 0])
    D = np.array([1, 0, 0])
    E = np.array([0, -1, 0])
    F = np.array([0, 1, 0])
    G = np.array([2, 0, 0])
    H = np.array([2, 1, 0])
    # Check they are adjacent
    assert segment_segment_distance(C, D, D, E) < 0.1
    assert segment_segment_distance(E, F, F, G) < 0.1
    segments = [(C, D), (D, E), (E, F), (F, G), (G, H)]
    assert self_collision(segments, clearance=0.1)

def test_parallel_segments_no_collision():
    C = np.array([-1, 0, 0])
    D = np.array([0, 0, 0])
    E = np.array([1, 0, 0])
    F = np.array([2, 0, 0])
    G = np.array([3, 0, 0])
    H = np.array([4, 0, 0])
    # Check they are adjacent
    assert segment_segment_distance(C, D, D, E) < 0.1
    assert segment_segment_distance(E, F, F, G) < 0.1
    segments = [(C, D), (D, E), (E, F), (F, G), (G, H)]
    assert not self_collision(segments, clearance=0.1)

def test_is_configuration_free():
    spheres = [make_sphere([0.0, 50.0, 0], 10)]
    robot = make_dummy_robot()
    q_safe = np.array([0, 0, 0, 0, 0, 0])
    assert is_configuration_free(q_safe, spheres, clearance=0.1, robot=robot)
    q_collide = np.array([np.pi/2, 0, 0, 0, 0, 0])
    assert not is_configuration_free(q_collide, spheres, clearance=0.1, robot=robot)

def test_is_edge_free_through_sphere():
    spheres = [make_sphere([0.0, 50.0, 0], 10)]
    robot = make_dummy_robot()
    q_a = np.array([0, 0, 0, 0, 0, 0])
    q_b = np.array([0.9*np.pi, 0, 0, 0, 0, 0])
    assert not is_edge_free(q_a, q_b, spheres, edge_resolution=0.1, clearance=0.1, robot=robot)