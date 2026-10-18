import numpy as np
from scipy.spatial import cKDTree

from hydrosim.mesh.poisson import bridson_poisson_disk
from hydrosim.mesh.ring import ring_points

R, r = 1000.0, 50.0


def test_bridson_min_spacing_and_domain():
    ring = ring_points(R, r)
    rng = np.random.default_rng(0)
    points = bridson_poisson_disk(R, r, 30, rng, ring)

    tree = cKDTree(points)
    nn_dist, _ = tree.query(points, k=2)
    assert nn_dist[:, 1].min() >= r - 1e-9

    radii = np.hypot(points[:, 0], points[:, 1])
    assert radii.max() <= R + 1e-9


def test_bridson_preserves_preplaced_prefix():
    ring = ring_points(R, r)
    rng = np.random.default_rng(0)
    points = bridson_poisson_disk(R, r, 30, rng, ring)

    assert np.array_equal(points[: len(ring)], ring)


def test_bridson_deterministic_given_seed():
    ring = ring_points(R, r)

    points_a = bridson_poisson_disk(R, r, 30, np.random.default_rng(42), ring)
    points_b = bridson_poisson_disk(R, r, 30, np.random.default_rng(42), ring)

    assert np.array_equal(points_a, points_b)
