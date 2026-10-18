import numpy as np
from scipy.spatial import Delaunay, Voronoi


def build_csr(tri: Delaunay) -> tuple[np.ndarray, np.ndarray]:
    """Vertex-adjacency sparsity pattern (CSR indptr/indices) from the Delaunay
    triangulation's edges. Built once from topology alone (no coordinates needed);
    edge_weights and cell_areas below, plus the Tier D solver later, all reuse this
    same pattern so weights/fluxes stay aligned to it by construction.
    """
    n = tri.points.shape[0]
    neighbors: list[set[int]] = [set() for _ in range(n)]
    for simplex in tri.simplices:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            i, j = int(simplex[a]), int(simplex[b])
            neighbors[i].add(j)
            neighbors[j].add(i)

    indptr = np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        indptr[i + 1] = indptr[i] + len(neighbors[i])
    indices = np.empty(indptr[-1], dtype=np.int64)
    for i in range(n):
        indices[indptr[i] : indptr[i + 1]] = sorted(neighbors[i])

    return indptr, indices


def edge_weights(
    points: np.ndarray,
    tri: Delaunay,
    csr_pattern: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Edge weight w_ij = (cot alpha + cot beta) / 2 for every edge in csr_pattern,
    where alpha/beta are the angles opposite edge ij in its one or two adjacent
    triangles (docs/HYDROSIM_DECISIONS.md #1 — this is algebraically the Voronoi
    face length over Delaunay edge length, computed the cheaper way).

    Returns a flat array parallel to csr_pattern's `indices` (one entry per directed
    (i, j) pair) — w_ij == w_ji by construction, so this is symmetric despite being
    stored once per direction. Boundary edges (only one adjacent triangle, e.g. the
    ring's hull edges) naturally get just the single cot/2 term since there's no
    second triangle to contribute to that edge's running sum below.
    """
    indptr, indices = csr_pattern
    edge_cot_sum: dict[tuple[int, int], float] = {}

    for simplex in tri.simplices:
        # (a, b, c) walks each edge (a, b) of the triangle with c as the opposite
        # vertex, so angle k below is the angle opposite edge (i, j).
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            i, j, k = int(simplex[a]), int(simplex[b]), int(simplex[c])
            v1 = points[i] - points[k]
            v2 = points[j] - points[k]
            cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            # Clips magnitude near +-1 to avoid a 1/0 cot blow-up as the angle nears
            # 0 or pi (sin_theta -> 0). Does NOT sanitize a NaN cos_theta (e.g. from
            # two coincident vertices producing a zero-length edge vector) -- clip
            # passes NaN through unchanged. Shouldn't occur given Poisson-disk
            # sampling's minimum-spacing guarantee, but is not actually guarded here.
            cos_theta = np.clip(cos_theta, -1.0 + 1e-12, 1.0 - 1e-12)
            sin_theta = np.sqrt(1.0 - cos_theta**2)
            cot = cos_theta / sin_theta

            edge = (i, j) if i < j else (j, i)
            edge_cot_sum[edge] = edge_cot_sum.get(edge, 0.0) + cot / 2.0

    n = len(indptr) - 1
    w = np.empty(indices.size, dtype=np.float64)
    for i in range(n):
        for pos in range(indptr[i], indptr[i + 1]):
            j = int(indices[pos])
            edge = (i, j) if i < j else (j, i)
            w[pos] = edge_cot_sum[edge]

    return w


def cell_areas(points: np.ndarray) -> np.ndarray:
    """Voronoi cell area A_i per vertex, via the shoelace formula.

    Only defined for vertices with a bounded cell (points.shape[0] - ring-adjacent
    hull vertices get an unbounded cell). Those entries are left as NaN — callers
    must build an interior mask (e.g. ~np.isnan(result)) rather than assuming every
    vertex has a valid area; summing interior areas will therefore fall short of the
    full domain area by the width of this excluded hull collar
    (docs/HYDROSIM_PLAN.md #6, item 1).

    Does not re-sort region vertices into cyclic order before the shoelace sum —
    empirically scipy's Voronoi already returns each region's vertices in cyclic
    order, verified separately; unlike mesh.lloyd's centroid helper, which does sort
    defensively, this trusts that.
    """
    n = points.shape[0]
    vor = Voronoi(points)
    areas = np.full(n, np.nan)

    for i in range(n):
        region = vor.regions[vor.point_region[i]]
        if not region or -1 in region:
            continue
        verts = vor.vertices[region]
        x, y = verts[:, 0], verts[:, 1]
        x_next, y_next = np.roll(x, -1), np.roll(y, -1)
        areas[i] = 0.5 * abs(np.sum(x * y_next - x_next * y))

    return areas
