import numpy as np
import pytest

from hydrosim.mesh.geometry import build_csr, cell_areas, edge_weights


class _FakeTri:
    """Stand-in for scipy.spatial.Delaunay exposing only what build_csr/edge_weights
    read (.points, .simplices) -- lets these tests hand-pick exact geometry without
    fighting Delaunay's ambiguous-diagonal behavior on symmetric point sets.
    """

    def __init__(self, points: np.ndarray, simplices: np.ndarray) -> None:
        self.points = points
        self.simplices = simplices


def _weight(indptr: np.ndarray, indices: np.ndarray, w: np.ndarray, i: int, j: int) -> float:
    for pos in range(indptr[i], indptr[i + 1]):
        if indices[pos] == j:
            return float(w[pos])
    raise AssertionError(f"edge ({i}, {j}) not present in csr_pattern")


def test_edge_weights_right_isoceles_triangle():
    # Vertex 0 at the right angle (90 deg); vertices 1 and 2 each at 45 deg. Exact
    # textbook cotangent values, independent of the formula under test.
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    tri = _FakeTri(points, np.array([[0, 1, 2]]))
    csr_pattern = build_csr(tri)
    w = edge_weights(points, tri, csr_pattern)
    indptr, indices = csr_pattern

    # Edge (1, 2) is opposite the 90 deg vertex: cot(90)/2 = 0.
    assert _weight(indptr, indices, w, 1, 2) == pytest.approx(0.0, abs=1e-12)
    # Edges (0, 1) and (0, 2) are each opposite a 45 deg vertex: cot(45)/2 = 0.5.
    assert _weight(indptr, indices, w, 0, 1) == pytest.approx(0.5)
    assert _weight(indptr, indices, w, 0, 2) == pytest.approx(0.5)


def test_build_csr_matches_single_triangle():
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    tri = _FakeTri(points, np.array([[0, 1, 2]]))
    indptr, indices = build_csr(tri)

    for i in range(3):
        neighbors = set(indices[indptr[i] : indptr[i + 1]])
        assert neighbors == {0, 1, 2} - {i}


def test_cell_areas_axis_cross():
    # The center's Voronoi cell is bounded by the 4 perpendicular bisectors to its
    # axis neighbors alone: the square [-1, 1] x [-1, 1], area 4 -- exact and
    # hand-computable, independent of the shoelace implementation under test.
    points = np.array(
        [
            [0.0, 0.0],
            [2.0, 0.0],
            [-2.0, 0.0],
            [0.0, 2.0],
            [0.0, -2.0],
        ]
    )
    areas = cell_areas(points)
    assert areas[0] == pytest.approx(4.0)
