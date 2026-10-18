import numpy as np


def ring_points(R: float, r: float) -> np.ndarray:
    """Evenly spaced points on the circle of radius R, at ~r arc-length spacing.

    These seed hydrosim.mesh.poisson.bridson_poisson_disk as pre-placed, pinned
    boundary points (see docs/HYDROSIM_DECISIONS.md #1), so callers must treat the
    first len(ring_points(...)) rows of the combined point set as the ring.
    """
    n = int(np.floor(2 * np.pi * R / r))
    if n < 1:
        raise ValueError(f"R={R} is too small relative to r={r} to place any ring points")
    theta = np.arange(n) * (2 * np.pi / n)
    return np.column_stack((R * np.cos(theta), R * np.sin(theta)))
