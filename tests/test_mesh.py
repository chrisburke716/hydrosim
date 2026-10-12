import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags

from hydrosim.config import MeshConfig
from hydrosim.mesh.state import build_mesh

MESH_R = 1000.0
MESH_r = 50.0


@pytest.fixture(scope="module")
def mesh():
    config = MeshConfig(mesh_seed=0, r=MESH_r, R=MESH_R, lloyd_max_iter=200, lloyd_tol=0.01)
    return build_mesh(config)


def test_operator_annihilates_constants(mesh):
    """Build the weighted Laplacian L = W - diag(rowsum(W)) explicitly as a sparse
    matrix (not just assert the identity algebraically) and check L @ ones ~= 0.

    This row-sum-zero property is actually guaranteed by construction for any L
    built this way, so the real purpose of the test is to catch implementation bugs
    upstream — e.g. mesh.w/csr_pattern.indices misaligned, or a NaN/Inf weight
    silently poisoning a row — not to validate the cotangent math itself.
    """
    indptr, indices = mesh.csr_pattern
    n = len(mesh.points)

    off_diag = csr_matrix((mesh.w, indices, indptr), shape=(n, n))
    row_sums = np.asarray(off_diag.sum(axis=1)).ravel()
    laplacian = off_diag - diags(row_sums)

    result = laplacian @ np.ones(n)
    assert np.max(np.abs(result)) < 1e-9


def test_area_conservation(mesh):
    """Sum of interior A_i should approach pi*R^2 but fall a bit short, because
    hull-adjacent vertices have unbounded Voronoi cells and are excluded (see
    mesh.geometry.cell_areas) — docs/HYDROSIM_PLAN.md #6 item 1's "minus a ring
    collar" caveat. The 0.8 lower bound is a loose sanity floor, not a derived
    constant: it should comfortably hold for any reasonable r/R ratio while still
    catching a badly broken area computation.
    """
    domain_area = np.pi * MESH_R**2
    interior_area = np.nansum(mesh.A)

    assert 0.8 * domain_area <= interior_area <= domain_area
