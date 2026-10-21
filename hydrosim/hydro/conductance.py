"""Per-edge conductance K_ij (docs/HYDROSIM_DECISIONS.md #2).

Build step 4: constant K with upwind dry gating. Step 5 replaces the body of
edge_conductance with Manning K(h_up, S), floor modes and the K_max cap; the
signature (eta and h in, one K per CSR entry out) is the seam the stepper relies on.
"""
import numpy as np


def edge_conductance(
    eta: np.ndarray,
    h: np.ndarray,
    rows: np.ndarray,
    indices: np.ndarray,
    edge_mask: np.ndarray,
    K: float,
) -> np.ndarray:
    """K_ij (m^2/s) for every directed CSR entry (rows[e], indices[e]).

    K where the entry is in `edge_mask` (Tier C active edges) and its *donor* - the
    higher-eta endpoint - is wet (h > 0); 0 otherwise, so a dry vertex
    can receive but never donate (DECISIONS #2 upwinding). Entries (i, j) and
    (j, i) pick the same donor, hence the same K -- except on exact ties (eta
    equal), where each direction takes its own row endpoint as donor, so K_ij != K_ji
    when one end is wet and the other dry. The flux there is exactly zero whatever K
    is, but stable_dt's row sums do see the asymmetry. Step 5 note: Manning K peaks
    as S -> 0, i.e. at ties, so break ties symmetrically (e.g. by index) there.
    """
    eta_row, eta_col = eta[rows], eta[indices]
    donor = np.where(eta_row >= eta_col, rows, indices)
    # On a tie the two directions would pick different donors; harmless, as the flux
    # w K (eta_j - eta_i) is exactly zero for equal eta regardless of K.
    wet = h[donor] > 0.0
    return np.where(edge_mask & wet, K, 0.0)
