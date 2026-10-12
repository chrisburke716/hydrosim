import numpy as np
import pyvista as pv
from scipy.spatial import Delaunay


def delaunay(points: np.ndarray) -> Delaunay:
    return Delaunay(points)


def to_pyvista(points: np.ndarray, tri: Delaunay) -> pv.PolyData:
    points_3d = np.column_stack((points, np.zeros(len(points))))
    n_tri = len(tri.simplices)
    faces = np.column_stack((np.full(n_tri, 3), tri.simplices)).ravel()
    return pv.PolyData(points_3d, faces)
