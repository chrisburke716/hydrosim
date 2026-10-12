import numpy as np
from scipy.spatial import Delaunay, Voronoi


def build_csr(tri: Delaunay) -> tuple[np.ndarray, np.ndarray]:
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
    indptr, indices = csr_pattern
    edge_cot_sum: dict[tuple[int, int], float] = {}

    for simplex in tri.simplices:
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            i, j, k = int(simplex[a]), int(simplex[b]), int(simplex[c])
            v1 = points[i] - points[k]
            v2 = points[j] - points[k]
            cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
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


def cell_areas(points: np.ndarray, tri: Delaunay) -> np.ndarray:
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
