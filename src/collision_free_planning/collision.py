import numpy as np
from src.collision_free_planning.obstacles import Sphere
from src.robot_arm import RobotArm
from src.collision_free_planning.joint_segments_creator import link_segments
from typing import List, Tuple


class CollisionChecker:
    """
    Collision checking for robot arm in configuration space with spherical obstacles.
    """

    def __init__(
        self, robot: RobotArm, spheres: List[Sphere], clearance: float
    ) -> None:
        """
        Args:
            robot (RobotArm): The robot model.
            spheres (List[Sphere]): List of spherical obstacles.
            clearance (float): Minimum allowed distance for collision-free.
        """
        self.robot: RobotArm = robot
        self.spheres: List[Sphere] = spheres
        self.clearance: float = clearance

    @staticmethod
    def segment_sphere_distance(
        A: np.ndarray, B: np.ndarray, C: np.ndarray, r: float
    ) -> float:
        """
        Compute minimal distance from segment AB to sphere (center C, radius r),
        returning the closest point distance minus r (surface-to-surface).
        """
        AB = B - A
        ab_norm_sq = np.dot(AB, AB)
        if ab_norm_sq < 1e-12:
            # Segment is a point
            dist = float(np.linalg.norm(A - C) - r)
            return dist
        t = np.dot(C - A, AB) / ab_norm_sq
        t = np.clip(t, 0, 1)
        closest = A + t * AB
        dist = float(np.linalg.norm(closest - C) - r)
        return dist

    def links_vs_spheres(self, segments: List[Tuple[np.ndarray, np.ndarray]]) -> bool:
        """
        Returns True if any segment is within clearance of any sphere (collision).
        """
        for A, B in segments:
            for s in self.spheres:
                if (
                    self.segment_sphere_distance(A, B, s.center, s.radius)
                    < self.clearance
                ):
                    return True
        return False

    @staticmethod
    def segment_segment_distance(
        A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray
    ) -> float:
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
                pq_norm_sq = np.dot(PQ, PQ)
                if pq_norm_sq < 1e-12:
                    # Segment is a point
                    return np.linalg.norm(P - R)
                t = np.dot(R - P, PQ) / pq_norm_sq
                t = np.clip(t, 0.0, 1.0)
                closest = P + t * PQ
                return np.linalg.norm(closest - R)

            dists = [
                point_to_segment(A, B, C),
                point_to_segment(A, B, D),
                point_to_segment(C, D, A),
                point_to_segment(C, D, B),
            ]
            return float(np.min(dists))

    def self_collision(self, segments: List[Tuple[np.ndarray, np.ndarray]]) -> bool:
        """
        Check non-adjacent segment pairs for self-collision (distance < clearance).
        Returns True if any such pair is too close.
        Zero-length segments are ignored for adjacency and collision.
        """
        # Filter out zero-length segments and keep their original indices
        nonzero_segments = [
            (idx, seg)
            for idx, seg in enumerate(segments)
            if np.linalg.norm(seg[1] - seg[0]) >= 1e-8
        ]
        n = len(nonzero_segments)
        for i in range(n):
            idx_i, seg_i = nonzero_segments[i]
            for j in range(i + 2, n):  # skip adjacent in filtered list
                idx_j, seg_j = nonzero_segments[j]
                if (
                    self.segment_segment_distance(
                        seg_i[0], seg_i[1], seg_j[0], seg_j[1]
                    )
                    < self.clearance
                ):
                    return True
        return False

    def is_configuration_free(self, q: np.ndarray) -> bool:
        """
        Returns True if configuration q is collision-free (no link-sphere or self-collision).
        """
        segments = link_segments(q, self.robot)
        if self.links_vs_spheres(segments):
            return False
        if self.self_collision(segments):
            return False
        return True

    def is_edge_free(
        self, q_a: np.ndarray, q_b: np.ndarray, edge_resolution: float
    ) -> bool:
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
            if not self.is_configuration_free(q):
                return False
        return True
