"""numba substep kernels for Tier D (build step 7; HYDROSIM_PLAN #5, DECISIONS #9).

The same substep as the numpy reference -- edge_conductance + stable_dt +
advective_dt (bounds) and stepper.step (flux) -- restructured so the transcendental
work runs once per *undirected* edge instead of once per directed CSR entry:

    edge_bounds: per edge e = (i, j), i < j, the eta-tie upwind depth, floor, slope,
        Manning K and velocity (K computed once, so K_ij == K_ji by construction);
        then per CSR row the conductance row sum for the diffusive bound.
    edge_flux: per CSR row the limiter outflow, then the limited net inflow, then
        the forward-Euler update of active vertices.

Bit-identical to the numpy reference, by construction and asserted in
tests/test_kernel.py: every per-edge value uses the reference's operation sequence
(no fastmath, so no FMA contraction or reassociation); the reverse entry's
eta_j - eta_i is the exact negation of the forward one; and every per-row sum
(numpy's bincount, a sequential loop in entry order) is accumulated sequentially
in CSR entry order. Off-mask / dry entries, which add a signed zero in numpy, are
skipped -- adding +-0 never changes a sum. The two pairwise numpy sums (Q_in,
Q_out) are left to the caller, in numpy. One dependency outside our code: numba
lowers np.cbrt as pow(x, 1/3) under a *local* fastmath flag so that LLVM rewrites it
into libm cbrt -- the same function numpy calls. Were that rewrite (or numpy's cbrt
path) to differ on another platform, the backends would diverge;
tests/test_kernel.py::test_numba_cbrt_matches_numpy checks it. **Any change to the reference
(conductance.py, stepper.step / stable_dt / advective_dt) must be mirrored here.**
"""
from dataclasses import dataclass

import numpy as np
from numba import njit

FLOOR_CODES = {"none": 0, "hard": 1, "ramp": 2}


@dataclass(frozen=True)
class EdgeList:
    """Undirected active edges, plus the map back from directed CSR entries.

    ei, ej: (n_edges,) endpoints with ei < ej, one per active edge (the forward CSR
        entry (ei, ej) defines its orientation). d: (n_edges,) edge length (m).
    entry_edge: (nnz,) edge of each CSR entry, -1 off the active-edge mask.
    entry_sign: (nnz,) +1.0 on the forward entry, -1.0 on the reverse (j, i) one:
        that entry's eta[col] - eta[row] is -(eta_ej - eta_ei).
    """

    ei: np.ndarray
    ej: np.ndarray
    d: np.ndarray
    entry_edge: np.ndarray
    entry_sign: np.ndarray


def build_edge_list(
    rows: np.ndarray, indices: np.ndarray, d: np.ndarray, edge_mask: np.ndarray, n: int
) -> EdgeList:
    """EdgeList from the directed CSR entries. Raises ValueError if the active-edge
    mask isn't symmetric (an active entry whose reverse is missing or inactive)."""
    rows64, cols64 = rows.astype(np.int64), indices.astype(np.int64)
    fwd = np.flatnonzero(edge_mask & (rows64 < cols64))
    rev = np.flatnonzero(edge_mask & (rows64 > cols64))
    if len(rev) != len(fwd) or np.any(edge_mask & (rows64 == cols64)):
        raise ValueError("active-edge mask is not symmetric")
    fwd_key = rows64[fwd] * n + cols64[fwd]
    order = np.argsort(fwd_key)
    rev_key = cols64[rev] * n + rows64[rev]
    pos = np.searchsorted(fwd_key[order], rev_key)
    pos = np.minimum(pos, len(fwd) - 1)
    if len(rev) and not np.array_equal(fwd_key[order][pos], rev_key):
        raise ValueError("active-edge mask is not symmetric")
    entry_edge = np.full(len(rows), -1, dtype=np.int64)
    entry_edge[fwd] = np.arange(len(fwd))
    entry_edge[rev] = order[pos]
    entry_sign = np.where(rows64 > cols64, -1.0, 1.0)
    return EdgeList(
        ei=rows64[fwd], ej=cols64[fwd], d=np.ascontiguousarray(d[fwd]),
        entry_edge=entry_edge, entry_sign=entry_sign,
    )


@njit(cache=True)
def edge_bounds(
    h, z, dirichlet, sea_level, A, active_idx, indptr, w, ei, ej, d, entry_edge,
    manning_n, K_max, floor_code, h_min, sqrt_s_eps, cfl, K_e, d_eta_e,
):
    """Fill K_e (Manning K per edge) and d_eta_e (eta_ej - eta_ei) for state h;
    return (stable_dt, advective_dt) exactly as the numpy reference computes them
    (inf when nothing conducts / flows)."""
    n = len(h)
    eta = np.empty(n)
    for i in range(n):
        eta[i] = sea_level if dirichlet[i] else z[i] + h[i]

    adv_min = np.inf
    for k in range(len(ei)):
        i, j = ei[k], ej[k]
        eta_i, eta_j = eta[i], eta[j]
        if eta_i > eta_j:
            h_up = h[i]
        elif eta_i < eta_j:
            h_up = h[j]
        else:
            h_up = max(h[i], h[j])
        if floor_code == 1:
            h_f = h_up if h_up > h_min else 0.0
        elif floor_code == 2:
            x = min(max(h_up / h_min, 0.0), 1.0)
            h_f = h_up * (x * x * (3.0 - 2.0 * x))
        else:
            h_f = h_up
        d_eta_e[k] = eta_j - eta_i
        if h_f > 0.0:
            sqrt_s = np.sqrt(abs(eta_i - eta_j) / d[k])
            root_s = max(sqrt_s, sqrt_s_eps)
            h23 = np.cbrt(h_f * h_f)
            K_e[k] = min(h_f * h23 / (manning_n * root_s), K_max)
            v = h23 * sqrt_s / manning_n
            if v > 0.0:
                adv_min = min(adv_min, d[k] / v)
        else:
            K_e[k] = 0.0

    best = np.inf
    for i in active_idx:
        acc = 0.0
        for e in range(indptr[i], indptr[i + 1]):
            k = entry_edge[e]
            if k >= 0:
                acc += w[e] * K_e[k]
        if acc > 0.0:
            best = min(best, A[i] / acc)
    stable = cfl * best if best < np.inf else np.inf
    adv = cfl * adv_min if adv_min < np.inf else np.inf
    return stable, adv


@njit(cache=True)
def edge_flux(
    h, A, active_idx, indptr, indices, w, entry_edge, entry_sign, K_e, d_eta_e,
    rain_rate, dt, net, h_new,
):
    """One limited forward-Euler substep (stepper.step): fill net (m^3/s into each
    vertex, all N) and h_new (h with active vertices updated); return n_limited."""
    n = len(h)
    alpha = np.ones(n)
    n_limited = 0
    for i in active_idx:
        out = 0.0
        for e in range(indptr[i], indptr[i + 1]):
            k = entry_edge[e]
            if k >= 0:
                raw = (w[e] * K_e[k]) * (entry_sign[e] * d_eta_e[k])
                out += max(-raw, 0.0)
        available = max(h[i], 0.0) * A[i] / dt
        if out > available:
            alpha[i] = available / out
            if alpha[i] < 1.0:  # the reference counts alpha < 1, not out > available
                n_limited += 1

    for i in range(n):
        acc = 0.0
        for e in range(indptr[i], indptr[i + 1]):
            k = entry_edge[e]
            if k >= 0:
                d_eta = entry_sign[e] * d_eta_e[k]
                raw = (w[e] * K_e[k]) * d_eta
                donor = i if d_eta < 0.0 else indices[e]
                acc += raw * alpha[donor]
        net[i] = acc

    h_new[:] = h
    for a in range(len(active_idx)):
        i = active_idx[a]
        h_new[i] = h[i] + dt * (net[i] / A[i] + rain_rate[a])
    return n_limited
