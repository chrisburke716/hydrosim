"""Per-edge Manning conductance K_ij (docs/HYDROSIM_DECISIONS.md #2).

Manning's q = h^(5/3) sqrt(S) / n written as q = K S, so

    K = min( h_f^(5/3) / (n sqrt(max(S, eps))),  K_max ),    S = |eta_i - eta_j| / d_ij

with h_f = apply_floor(h_up) and h_up the depth at the upwind (higher-eta) end.
Note the 1/sqrt(S): K shrinks with slope and diverges over flat lakes, which is what
K_max is for. The signature (eta and h in, one value per CSR entry out) is the seam
the stepper relies on.
"""
from dataclasses import dataclass

import numpy as np

from hydrosim.config import HydroConfig

# Floor on S solely to avoid 0 division at ties, where the flux is exactly zero
# whatever K is. The value only shows in the tie K that stable_dt sees: it saturates
# the cap for h_f >= (K_max n sqrt(eps))^(3/5), ~5.6 mm at the defaults (~22 mm at
# K_max = 5e4); below that, tie K = h_f^(5/3) / (n sqrt(eps)) < K_max.
_S_EPS = 1e-12
_SQRT_S_EPS = np.sqrt(_S_EPS)


@dataclass(frozen=True)
class EdgeFlow:
    """Per directed CSR entry (rows[e], indices[e]), both (nnz,):

    K: conductance (m^2/s), capped, 0 off the active-edge mask or where the floored
        upwind depth is 0. K[e] equals K at the transposed entry bit-exactly.
    v: uncapped Manning velocity h_f^(2/3) sqrt(S) / n (m/s) for the advective dt
        bound (DECISIONS #3), 0 wherever K is. Conservative under the cap: the
        velocity actually carried, K S / h_f, is <= v.
    """

    K: np.ndarray
    v: np.ndarray


def apply_floor(h: np.ndarray, h_min: float, mode: str) -> np.ndarray:
    """Minimum-depth floor on the upwind depth (DECISIONS #2), a numerical safeguard:

    none: h unchanged.
    hard: h where h > h_min, else 0.
    ramp: h * smoothstep(h / h_min), smoothstep(x) = x^2 (3 - 2x) clipped to [0, 1];
        equals h for h >= h_min and ~3 h^3 / h_min^2 as h -> 0.
    All modes map 0 to 0, so a dry donor never conducts.
    """
    if mode == "none":
        return h
    if mode == "hard":
        return np.where(h > h_min, h, 0.0)
    if mode == "ramp":
        x = np.clip(h / h_min, 0.0, 1.0)
        return h * (x * x * (3.0 - 2.0 * x))
    raise ValueError(f"unknown floor mode {mode!r}")


def edge_conductance(
    eta: np.ndarray,
    h: np.ndarray,
    rows: np.ndarray,
    indices: np.ndarray,
    d: np.ndarray,
    edge_mask: np.ndarray,
    config: HydroConfig,
) -> EdgeFlow:
    """Manning K and velocity for every directed CSR entry.

    eta, h: (N,) free surface and depth (m). d: (nnz,) edge length (m), > 0 on
    masked-in entries. Upwinding: h_up is the depth of the higher-eta endpoint, so
    a dry vertex can receive but never donate. On an exact tie h_up = max(h_i, h_j),
    a rule that doesn't depend on entry direction, so every input to K is symmetric
    under (i, j) -> (j, i) and K_ij == K_ji bit-exactly (antisymmetric flux; and
    stable_dt sees one stiffness per edge -- ties are where K peaks at K_max).
    Known degenerate case (accepted in step 5 review): a *dry* active vertex with
    z exactly == sea_level next to the ocean ties with it and takes the ocean's
    depth, so K = K_max and stable_dt collapses (~0.01 s) though the flux is zero.
    Continuous generators never hit it; terrain that clamps z to sea level would.
    """
    eta_row, eta_col = eta[rows], eta[indices]
    h_row, h_col = h[rows], h[indices]
    h_up = np.where(
        eta_row > eta_col, h_row, np.where(eta_row < eta_col, h_col, np.maximum(h_row, h_col))
    )
    h_f = np.where(edge_mask, apply_floor(h_up, config.h_min, config.floor_mode), 0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.abs(eta_row - eta_col) / d
    S = np.where(edge_mask, S, 0.0)  # off-mask d may be anything; K is 0 there anyway
    sqrt_s = np.sqrt(S)
    # == sqrt(max(S, eps)) bit-exactly (IEEE sqrt is monotone, correctly rounded).
    root_s = np.maximum(sqrt_s, _SQRT_S_EPS)
    # h_f^(5/3) = h_f * h_f^(2/3): one fractional power serves both K and v.
    h23 = np.cbrt(h_f * h_f)
    K = np.minimum(h_f * h23 / (config.manning_n * root_s), config.K_max)
    v = h23 * sqrt_s / config.manning_n
    wet = h_f > 0.0
    return EdgeFlow(K=np.where(wet, K, 0.0), v=np.where(wet, v, 0.0))
