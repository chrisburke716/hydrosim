import numpy as np
import pytest

from hydrosim.mesh.ring import ring_points


def test_ring_points_radius_and_count():
    R, r = 1000.0, 50.0
    points = ring_points(R, r)

    expected_n = int(np.floor(2 * np.pi * R / r))
    assert len(points) == expected_n

    radii = np.hypot(points[:, 0], points[:, 1])
    assert radii == pytest.approx(R)


def test_ring_points_evenly_spaced():
    points = ring_points(1000.0, 50.0)

    angles = np.mod(np.arctan2(points[:, 1], points[:, 0]), 2 * np.pi)
    angles.sort()
    deltas = np.diff(angles)
    wrap_delta = angles[0] + 2 * np.pi - angles[-1]

    assert np.append(deltas, wrap_delta) == pytest.approx(deltas[0])
