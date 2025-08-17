from dataclasses import dataclass
from typing import Iterable
import numpy as np


@dataclass
class Sphere:
    center: np.ndarray  # shape (3,)
    radius: float


def make_sphere(center: Iterable[float], radius: float) -> Sphere:
    """
    Utility to create a Sphere from an iterable center and a radius.
    Args:
        center (Iterable[float]): Center coordinates (x, y, z)
        radius (float): Sphere radius
    Returns:
        Sphere: The created sphere object
    """
    return Sphere(center=np.array(center, dtype=float), radius=radius)
