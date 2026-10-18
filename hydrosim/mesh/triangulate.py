import numpy as np
import pyvista as pv
from scipy.spatial import Delaunay


def delaunay(points: np.ndarray) -> Delaunay:
    """The single source of truth for the mesh's triangulation — Lloyd relaxation,
    edge weights, and cell areas are all derived from one Delaunay call (this one),
    so they cannot disagree on near-degenerate point configurations.
    """
    return Delaunay(points)


def to_pyvista(points: np.ndarray, tri: Delaunay) -> pv.PolyData:
    """Wrap the triangulation as pyvista.PolyData for rendering.

    This module and viz/ are the only two places allowed to import pyvista for the
    simulation itself — the solver (hydro/) must stay headless/numpy-only
    (docs/HYDROSIM_PLAN.md #3/#4). One-off QA scripts under scripts/ (e.g.
    mesh_render.py) are an accepted exception: they're diagnostic tools outside the
    simulation/viz path, not simulation code.
    """
    points_3d = np.column_stack((points, np.zeros(len(points))))
    n_tri = len(tri.simplices)
    # PolyData's flat face format per triangle: [vertex_count, i0, i1, i2].
    faces = np.column_stack((np.full(n_tri, 3), tri.simplices)).ravel()
    return pv.PolyData(points_3d, faces)
