"""Closed depressions of a bed z on the mesh graph (build step 8 QA), and the
priority-flood tree build step 9's accumulation routes on. Diagnostic, except that priority_flood also
builds the prefilled initial condition (stepper.initial_h, HydroConfig.prefill) --
once, before any step; nothing here runs inside the time loop.
"""
import heapq

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def flood_tree(
    z: np.ndarray, indptr: np.ndarray, indices: np.ndarray, seeds: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Priority flood inward from the `seeds` (bool, (N,): the outlets, filled at
    their own z), returning (fill, order, parent):

    fill: (N,) spill surface, the lowest level water at each vertex can drain at.
        fill >= z everywhere; fill > z exactly on closed depressions; +inf where a
        vertex has no path to a seed.
    order: the reachable vertices in pop order (by level, so a seed above some
        non-seed pops after it). Pop levels never
        decrease (a vertex is pushed at max(level, z) >= the level popping it), so
        fill_j < fill_i implies j precedes i, and every parent precedes its child:
        reversed, it is a topological order for any routing on fill (step 9).
    parent: (N,) the vertex whose pop last lowered fill[i] -- on open slopes the
        first (lowest) neighbour popped, inside a filled depression the neighbour
        the flood reached it from, so a lake's tree converges on its spill point.
        -1 on seeds and unreachable vertices.

    Ties pop by vertex index (heap entries are (level, index)), so all three are
    deterministic.
    """
    n = len(z)
    fill = np.full(n, np.inf)
    parent = np.full(n, -1)
    done = np.zeros(n, dtype=bool)
    order = []
    fill[seeds] = z[seeds]
    heap = [(z[i], i) for i in np.flatnonzero(seeds)]
    heapq.heapify(heap)
    while heap:
        level, i = heapq.heappop(heap)
        if done[i]:
            continue
        done[i] = True
        order.append(i)
        for j in indices[indptr[i]:indptr[i + 1]]:
            cand = max(level, z[j])
            if not done[j] and cand < fill[j]:
                fill[j] = cand
                parent[j] = i
                heapq.heappush(heap, (cand, j))
    return fill, np.array(order, dtype=np.int64), parent


def priority_flood(
    z: np.ndarray, indptr: np.ndarray, indices: np.ndarray, seeds: np.ndarray
) -> np.ndarray:
    """Spill surface only: flood_tree's `fill` (see there). Also builds the
    prefilled initial condition, so its output must not change for a given input."""
    return flood_tree(z, indptr, indices, seeds)[0]


def spill_tree(
    z: np.ndarray, indptr: np.ndarray, indices: np.ndarray, dirichlet: np.ndarray,
    sea_level: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """flood_tree seeded from the Dirichlet ocean with its surface pinned at
    sea_level (the solver's eta there), not its bed: the one convention shared by
    the prefilled initial condition, the accumulation diagnostic and the QA
    scripts. On the Dirichlet vertices themselves fill is their bed z, so fill > z
    marks closed depressions only (the ocean is not a basin)."""
    fill, order, parent = flood_tree(
        np.where(dirichlet, sea_level, z), indptr, indices, dirichlet
    )
    fill[dirichlet] = z[dirichlet]
    return fill, order, parent


def spill_surface(
    z: np.ndarray, indptr: np.ndarray, indices: np.ndarray, dirichlet: np.ndarray,
    sea_level: float,
) -> np.ndarray:
    """spill_tree's fill only (see there)."""
    return spill_tree(z, indptr, indices, dirichlet, sea_level)[0]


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
