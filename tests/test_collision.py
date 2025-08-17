import numpy as np
from src.collision_free_planning.collision import CollisionChecker
from src.collision_free_planning.obstacles import make_sphere
from src.robot_arm import DHParameter, JointLimits, RobotArm

DUMMY_ROBOT = RobotArm(
    [DHParameter(a=10, alpha=0, d=0, theta=0) for _ in range(6)],
    [JointLimits(min_angle=-np.pi, max_angle=np.pi) for _ in range(6)],
)


def test_segment_through_sphere_collision():
    A = np.array([0, 0, -2])
    B = np.array([0, 0, 2])
    sphere = make_sphere([0, 0, 0], 1.0)
    checker = CollisionChecker(robot=DUMMY_ROBOT, spheres=[sphere], clearance=0.1)
    assert checker.segment_sphere_distance(A, B, sphere.center, sphere.radius) < 0
    assert checker.links_vs_spheres([(A, B)])


def test_distant_segment_vs_sphere_no_collision():
    A = np.array([5, 5, 5])
    B = np.array([6, 5, 5])
    sphere = make_sphere([0, 0, 0], 1.0)
    checker = CollisionChecker(robot=DUMMY_ROBOT, spheres=[sphere], clearance=0.1)
    assert checker.segment_sphere_distance(A, B, sphere.center, sphere.radius) > 0.1
    assert not checker.links_vs_spheres([(A, B)])


def test_nonadjacent_segments_crossing_collision():
    C = np.array([-1, 0, 0])
    D = np.array([1, 0, 0])
    E = np.array([0, -1, 0])
    F = np.array([0, 1, 0])
    G = np.array([2, 0, 0])
    H = np.array([2, 1, 0])
    # Check they are adjacent
    assert CollisionChecker.segment_segment_distance(C, D, D, E) < 0.1
    assert CollisionChecker.segment_segment_distance(E, F, F, G) < 0.1
    segments = [(C, D), (D, E), (E, F), (F, G), (G, H)]
    checker = CollisionChecker(robot=DUMMY_ROBOT, spheres=[], clearance=0.1)
    assert checker.self_collision(segments)


def test_parallel_segments_no_collision():
    C = np.array([-1, 0, 0])
    D = np.array([0, 0, 0])
    E = np.array([1, 0, 0])
    F = np.array([2, 0, 0])
    G = np.array([3, 0, 0])
    H = np.array([4, 0, 0])
    # Check they are adjacent
    assert CollisionChecker.segment_segment_distance(C, D, D, E) < 0.1
    assert CollisionChecker.segment_segment_distance(E, F, F, G) < 0.1
    segments = [(C, D), (D, E), (E, F), (F, G), (G, H)]
    checker = CollisionChecker(robot=DUMMY_ROBOT, spheres=[], clearance=0.1)
    assert not checker.self_collision(segments)


def test_is_configuration_free():
    spheres = [make_sphere([0.0, 50.0, 0], 10)]
    checker = CollisionChecker(robot=DUMMY_ROBOT, spheres=spheres, clearance=0.1)
    q_safe = np.array([0, 0, 0, 0, 0, 0])
    assert checker.is_configuration_free(q_safe)
    q_collide = np.array([np.pi / 2, 0, 0, 0, 0, 0])
    assert not checker.is_configuration_free(q_collide)


def test_is_edge_free_through_sphere():
    spheres = [make_sphere([0.0, 50.0, 0], 10)]
    checker = CollisionChecker(robot=DUMMY_ROBOT, spheres=spheres, clearance=0.1)
    q_a = np.array([0, 0, 0, 0, 0, 0])
    q_b = np.array([0.9 * np.pi, 0, 0, 0, 0, 0])
    assert not checker.is_edge_free(q_a, q_b, edge_resolution=0.1)


def test_segment_segment_distance_zero_length_segments():
    # Edge case where both segments are zero length
    A = np.array([1, 2, 3])
    B = np.array([1, 2, 3])  # Zero-length segment
    C = np.array([4, 5, 6])
    D = np.array([4, 5, 6])  # Zero-length segment
    dist = CollisionChecker.segment_segment_distance(A, B, C, D)
    expected = np.linalg.norm(A - C)
    assert np.isclose(dist, expected), f"Expected {expected}, got {dist}"


def test_segment_segment_distance_one_zero_length_segment():
    # Edge case where one segment is zero length, one is a line
    A = np.array([1, 2, 3])
    B = np.array([1, 2, 3])  # Zero-length
    C = np.array([4, 5, 6])
    D = np.array([7, 8, 9])
    dist = CollisionChecker.segment_segment_distance(A, B, C, D)
    # Should match point-to-segment distance
    v = D - C
    t = np.dot(A - C, v) / np.dot(v, v)
    t = np.clip(t, 0, 1)
    closest = C + t * v
    expected = np.linalg.norm(A - closest)
    assert np.isclose(dist, expected), f"Expected {expected}, got {dist}"


def test_self_collision_ignores_zero_length_segments():
    # Segments: two zero-length, four normal in between
    C = np.array([-1, 0, 0])
    D = np.array([0, 0, 0])
    E = np.array([1, 0, 0])
    F = np.array([2, 0, 0])
    G = np.array([3, 0, 0])
    segments = [(C, D), (D, D), (D, E), (E, F), (F, F), (F, G)]
    checker = CollisionChecker(robot=DUMMY_ROBOT, spheres=[], clearance=0.1)
    # The zero-length segments might cause the non-adjacent segments to be considered adjacent
    # but they should be ignored
    assert not checker.self_collision(segments)
