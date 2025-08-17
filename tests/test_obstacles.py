import numpy as np
import pytest
from src.collision_free_planning.obstacles import Sphere, make_sphere


def test_make_sphere():
    center = [1.0, 2.0, 3.0]
    radius = 0.5
    s = make_sphere(center, radius)
    assert isinstance(s, Sphere)
    assert np.allclose(s.center, np.array(center))
    assert s.radius == radius


def test_sphere_list():
    spheres = [
        make_sphere([0, 0, 0], 1.0),
        make_sphere([1, 2, 3], 0.5),
        make_sphere([-1, -2, -3], 2.0),
    ]
    assert all(isinstance(s, Sphere) for s in spheres)
    assert len(spheres) == 3
    # Check that centers and radii are correct
    assert np.allclose(spheres[0].center, [0, 0, 0])
    assert spheres[0].radius == 1.0
    assert np.allclose(spheres[1].center, [1, 2, 3])
    assert spheres[1].radius == 0.5
    assert np.allclose(spheres[2].center, [-1, -2, -3])
    assert spheres[2].radius == 2.0

    # TODO: Change this whole test later to add obstacles from a yaml file
