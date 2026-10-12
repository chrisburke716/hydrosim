import numpy as np
from scipy.spatial import Voronoi


def _polygon_centroid(vertices: np.ndarray) -> np.ndarray:
    """Area centroid of a convex polygon (the shoelace-weighted centroid, not the
    plain vertex average — the two differ for irregular cells).

    `vertices` need not already be in cyclic order: scipy's Voronoi region vertex
    order is not documented/guaranteed, so this sorts by angle around the vertex
    mean first. That's safe here specifically because Voronoi cells are convex.
    """
    center = vertices.mean(axis=0)
    angles = np.arctan2(vertices[:, 1] - center[1], vertices[:, 0] - center[0])
    vertices = vertices[np.argsort(angles)]

    x, y = vertices[:, 0], vertices[:, 1]
    x_next, y_next = np.roll(x, -1), np.roll(y, -1)
    cross = x * y_next - x_next * y
    area = cross.sum() / 2.0
    cx = ((x + x_next) * cross).sum() / (6.0 * area)
    cy = ((y + y_next) * cross).sum() / (6.0 * area)
    return np.array([cx, cy])


def lloyd_relax(
    points: np.ndarray,
    n_ring: int,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, list[float]]:
    """Lloyd relaxation: iteratively move each interior point to its Voronoi cell's
    centroid. Points[:n_ring] (the ring) are never moved — they stay fixed as the
    boundary that keeps every interior cell's Voronoi region bounded.

    `tol` is an absolute displacement (same units as `points`), not a fraction of
    r — callers (e.g. mesh.state.build_mesh) are responsible for scaling
    MeshConfig.lloyd_tol by r before calling this.

    Stops early once the mean per-iteration displacement drops below `tol`, else
    runs the full `max_iter`. Returns the relaxed points and the per-iteration mean
    displacement (for convergence diagnostics, e.g. scripts/mesh_quality_report.py).
    """
    points = points.copy()
    displacement_log: list[float] = []

    for _ in range(max_iter):
        vor = Voronoi(points)
        new_points = points.copy()
        displacements = []

        for i in range(n_ring, len(points)):
            region = vor.regions[vor.point_region[i]]
            if not region or -1 in region:
                # Unbounded region (no enclosing ring on this side) — shouldn't
                # happen for interior points given the ring encloses them, but skip
                # rather than crash if it ever does near-degenerately occur.
                continue
            centroid = _polygon_centroid(vor.vertices[region])
            displacements.append(float(np.hypot(*(centroid - points[i]))))
            new_points[i] = centroid

        points = new_points
        mean_disp = float(np.mean(displacements)) if displacements else 0.0
        displacement_log.append(mean_disp)

        if mean_disp < tol:
            break

    return points, displacement_log
