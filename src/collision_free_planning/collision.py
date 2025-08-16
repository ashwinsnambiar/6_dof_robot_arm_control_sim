import numpy as np
from src.collision_free_planning.obstacles import Sphere
from src.robot_arm import RobotArm
from typing import List, Tuple

def segment_sphere_distance(A: np.ndarray, B: np.ndarray, C: np.ndarray, r: float) -> float:
    """
    Compute minimal distance from segment AB to sphere (center C, radius r),
    returning the closest point distance minus r (surface-to-surface).
    """
    AB = B - A
    t = np.dot(C - A, AB) / np.dot(AB, AB)
    t = np.clip(t, 0, 1)
    closest = A + t * AB
    dist = float(np.linalg.norm(closest - C) - r)
    return dist

def links_vs_spheres(segments: List[Tuple[np.ndarray, np.ndarray]], spheres: List[Sphere], clearance: float) -> bool:
    """
    Returns True if any segment is within clearance of any sphere (collision).
    """
    for (A, B) in segments:
        for s in spheres:
            if segment_sphere_distance(A, B, s.center, s.radius) < clearance:
                return True
    return False

def segment_segment_distance(A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray) -> float:
    """
    Compute minimal distance between two 3D segments AB and CD.
    """
    u = B - A
    v = D - C
    w = A - C
    a = np.dot(u, u)
    b = np.dot(u, v)
    c = np.dot(v, v)
    d = np.dot(u, w)
    e = np.dot(v, w)
    denom = a * c - b * b
    s, t = 0.0, 0.0
    if denom != 0:
        # line segments are not parallel
        s = (b * e - c * d) / denom
        t = (a * e - b * d) / denom
        s = np.clip(s, 0.0, 1.0)
        t = np.clip(t, 0.0, 1.0)
        closest_point_seg1 = A + s * u
        closest_point_seg2 = C + t * v
        dist = closest_point_seg1 - closest_point_seg2
        return float(np.linalg.norm(dist))
    else:
        # Segments are parallel; check all endpoint-to-segment distances
        def point_to_segment(P, Q, R):
            PQ = Q - P
            t = np.dot(R - P, PQ) / np.dot(PQ, PQ)
            t = np.clip(t, 0.0, 1.0)
            closest = P + t * PQ
            return np.linalg.norm(closest - R)
        dists = [
            point_to_segment(A, B, C),
            point_to_segment(A, B, D),
            point_to_segment(C, D, A),
            point_to_segment(C, D, B)
        ]
        return float(np.min(dists))

def self_collision(segments: List[Tuple[np.ndarray, np.ndarray]], clearance: float) -> bool:
    """
    Check non-adjacent segment pairs for self-collision (distance < clearance).
    Returns True if any such pair is too close.
    """
    n = len(segments)
    for i in range(n):
        for j in range(i+2, n):  # skip adjacent (i, i+1)
            if segment_segment_distance(segments[i][0], segments[i][1], segments[j][0], segments[j][1]) < clearance:
                return True
    return False

from src.collision_free_planning.joint_segments_creator import link_segments

def is_configuration_free(q: np.ndarray, spheres: List[Sphere], clearance: float, robot: RobotArm) -> bool:
    """
    Returns True if configuration q is collision-free (no link-sphere or self-collision).
    """
    segments = link_segments(q, robot)
    if links_vs_spheres(segments, spheres, clearance):
        print("Links vs spheres false")
        return False
    if self_collision(segments, clearance):
        print("self collision false")
        return False
    return True

def is_edge_free(q_a: np.ndarray, q_b: np.ndarray, spheres: List[Sphere], edge_resolution: float, clearance: float, robot: RobotArm) -> bool:
    """
    Returns True if all interpolated configurations between q_a and q_b are collision-free.
    Discretizes the edge based on edge_resolution and max joint delta.
    """
    delta = np.abs(q_b - q_a)
    max_delta = np.max(delta)
    M = int(np.ceil(max_delta / edge_resolution))
    if M < 1:
        M = 1
    for k in range(1, M + 1):
        q = q_a + (k / M) * (q_b - q_a)
        if not is_configuration_free(q, spheres, clearance, robot):
            return False
    return True
