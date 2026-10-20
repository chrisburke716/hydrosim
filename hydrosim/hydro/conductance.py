"""Per-edge conductance K_ij (docs/HYDROSIM_DECISIONS.md #2).

Build step 4: constant K with upwind dry gating. Step 5 replaces the body of
edge_conductance with Manning K(h_up, S), floor modes and the K_max cap; the
signature (eta in, one K per CSR entry out) is the seam the stepper relies on.
"""
import numpy as np


def edge_conductance(
    eta: np.ndarray,
    z: np.ndarray,
    rows: np.ndarray,
    indices: np.ndarray,
    edge_mask: np.ndarray,
    K: float,
) -> np.ndarray:
    """K_ij (m^2/s) for every directed CSR entry (rows[e], indices[e]).

    K where the entry is in `edge_mask` (Tier C active edges) and its *donor* - the
    higher-eta endpoint - is wet (h = eta - z > 0); 0 otherwise, so a dry vertex
    can receive but never donate (DECISIONS #2 upwinding). Ties (eta equal) carry no
    flux whatever K is; the row endpoint is taken as donor then. Symmetric: entries
    (i, j) and (j, i) pick the same donor, hence the same K.
    """
    h = eta - z
    eta_row, eta_col = eta[rows], eta[indices]
    donor = np.where(eta_row >= eta_col, rows, indices)
    # On a tie the two directions would pick different donors; harmless, as the flux
    # w K (eta_j - eta_i) is exactly zero for equal eta regardless of K.
    wet = h[donor] > 0.0
    return np.where(edge_mask & wet, K, 0.0)
