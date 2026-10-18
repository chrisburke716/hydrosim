"""Radial island envelope (docs/HYDROSIM_DECISIONS.md #6), shared by every generator
that wants a land mass fading to a flat, wet ocean floor at the ring."""
import numpy as np


def radial_fraction(x: np.ndarray, y: np.ndarray, R: float) -> np.ndarray:
    """rho = sqrt(x^2 + y^2) / R: 0 at the domain centre, 1 on the ring."""
    return np.hypot(x, y) / R


def smoothstep_down(rho: np.ndarray, inner: float, outer: float) -> np.ndarray:
    """Cubic smoothstep falling from 1 (rho <= inner) to 0 (rho >= outer).

    In between, 1 - (3t^2 - 2t^3) with t = (rho - inner) / (outer - inner), so the
    value and first derivative are continuous at both ends. Requires
    0 < inner < outer; raises ValueError otherwise.
    """
    if not 0.0 < inner < outer:
        raise ValueError(f"need 0 < inner < outer, got inner={inner}, outer={outer}")
    t = np.clip((np.asarray(rho, dtype=float) - inner) / (outer - inner), 0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def apply_envelope(
    f: np.ndarray,
    rho: np.ndarray,
    relief: float,
    ring_depth: float,
    inner: float,
    outer: float,
) -> np.ndarray:
    """z = relief * f * m(rho) - ring_depth * (1 - m(rho)), m = smoothstep_down.

    `f` is the generator's land shape (nominally in [0, 1]); `rho` = r / R. Beyond
    `outer`, z is exactly -ring_depth regardless of f — the flat wet collar the ring
    sits in. Output in m, same shape as f.
    """
    m = smoothstep_down(rho, inner, outer)
    return relief * f * m - ring_depth * (1.0 - m)
