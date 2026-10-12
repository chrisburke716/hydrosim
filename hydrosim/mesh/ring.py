import numpy as np


def ring_points(R: float, r: float) -> np.ndarray:
    n = int(np.floor(2 * np.pi * R / r))
    theta = np.arange(n) * (2 * np.pi / n)
    return np.column_stack((R * np.cos(theta), R * np.sin(theta)))
