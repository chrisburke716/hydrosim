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
    indptr, indices = mesh.csr_pattern
    n = len(mesh.points)

    off_diag = csr_matrix((mesh.w, indices, indptr), shape=(n, n))
    row_sums = np.asarray(off_diag.sum(axis=1)).ravel()
    laplacian = off_diag - diags(row_sums)

    result = laplacian @ np.ones(n)
    assert np.max(np.abs(result)) < 1e-9


def test_area_conservation(mesh):
    domain_area = np.pi * MESH_R**2
    interior_area = np.nansum(mesh.A)

    assert 0.8 * domain_area <= interior_area <= domain_area
