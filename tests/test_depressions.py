"""Priority flood + basin labels on a hand-built path graph (build step 8)."""
import numpy as np

from hydrosim.diagnostics.depressions import basin_labels, priority_flood


def path_csr(n: int):
    """CSR of the path 0 - 1 - ... - n-1."""
    nbrs = [[j for j in (i - 1, i + 1) if 0 <= j < n] for i in range(n)]
    indptr = np.concatenate([[0], np.cumsum([len(a) for a in nbrs])])
    return indptr, np.array([j for a in nbrs for j in a])


def test_priority_flood_and_labels_closed_form():
    """Outlet at vertex 0. Climbing from it, the levels are 5 (rim at 1) until the
    rim at 6 (7), then 8: vertices 2-5 (two nested dips, z = 2 and 1) fill to 5 as
    one basin, vertex 7 fills to 7 as a second; vertex 9 is cut off (no edges to
    it from 8 in this graph -> +inf, a basin of its own)."""
    z = np.array([0.0, 5, 2, 4, 1, 3, 7, 2, 8, 0])
    indptr, indices = path_csr(9)
    indptr = np.append(indptr, indptr[-1])  # vertex 9: isolated
    seeds = np.zeros(10, dtype=bool)
    seeds[0] = True

    fill = priority_flood(z, indptr, indices, seeds)
    np.testing.assert_array_equal(fill, [0, 5, 5, 5, 5, 5, 7, 7, 8, np.inf])
    np.testing.assert_array_equal(
        basin_labels(fill, z, indptr, indices), [-1, -1, 0, 0, 0, 0, -1, 1, -1, 2]
    )
