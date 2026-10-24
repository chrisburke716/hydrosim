"""Closed depressions of a bed z on the mesh graph (build step 8 QA; the first piece of
build step 9's priority-flood pipeline). Diagnostic, except that priority_flood also
builds the prefilled initial condition (stepper.initial_h, HydroConfig.prefill) --
once, before any step; nothing here runs inside the time loop.
"""
import heapq

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def priority_flood(
    z: np.ndarray, indptr: np.ndarray, indices: np.ndarray, seeds: np.ndarray
) -> np.ndarray:
    """Spill surface: the lowest level water at each vertex can drain at, flooding
    inward from the `seeds` (bool, (N,): the outlets, e.g. Tier C's Dirichlet set,
    filled at their own z). fill >= z everywhere; fill > z exactly on closed
    depressions. Vertices with no path to a seed get +inf."""
    fill = np.full(len(z), np.inf)
    done = np.zeros(len(z), dtype=bool)
    fill[seeds] = z[seeds]
    heap = [(z[i], i) for i in np.flatnonzero(seeds)]
    heapq.heapify(heap)
    while heap:
        level, i = heapq.heappop(heap)
        if done[i]:
            continue
        done[i] = True
        for j in indices[indptr[i]:indptr[i + 1]]:
            cand = max(level, z[j])
            if not done[j] and cand < fill[j]:
                fill[j] = cand
                heapq.heappush(heap, (cand, j))
    return fill


def spill_surface(
    z: np.ndarray, indptr: np.ndarray, indices: np.ndarray, dirichlet: np.ndarray,
    sea_level: float,
) -> np.ndarray:
    """priority_flood seeded from the Dirichlet ocean with its surface pinned at
    sea_level (the solver's eta there), not its bed: the one convention shared by
    the prefilled initial condition and the QA scripts. On the Dirichlet vertices
    themselves it returns their bed z, so fill > z marks closed depressions only
    (the ocean is not a basin)."""
    fill = priority_flood(np.where(dirichlet, sea_level, z), indptr, indices, dirichlet)
    fill[dirichlet] = z[dirichlet]
    return fill


def basin_labels(
    fill: np.ndarray, z: np.ndarray, indptr: np.ndarray, indices: np.ndarray
) -> np.ndarray:
    """Label each closed depression: connected components of {fill > z}, numbered
    0..n-1 in order of their lowest vertex index, -1 elsewhere. Nested dips under
    one spill level are one basin. Every vertex of a basin shares one fill level (on
    adjacent flooded vertices the flood gives fill_j <= fill_i and vice versa)."""
    flooded = fill > z
    n = len(z)
    rows = np.repeat(np.arange(n), np.diff(indptr))
    keep = flooded[rows] & flooded[indices]
    graph = csr_matrix((np.ones(keep.sum()), (rows[keep], indices[keep])), shape=(n, n))
    _, comp = connected_components(graph, directed=False)
    labels = np.full(n, -1)
    # Renumber the flooded vertices' components densely; np.unique sorts by component
    # id, which connected_components assigns in order of first vertex.
    _, labels[flooded] = np.unique(comp[flooded], return_inverse=True)
    return labels
