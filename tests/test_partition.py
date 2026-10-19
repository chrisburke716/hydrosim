import dataclasses
import os
from pathlib import Path

import numpy as np
import pytest

from hydrosim.config import MeshConfig, PartitionConfig, TerrainConfig
from hydrosim.hydro.partition import build_partition, ocean_mask, partition_key
from hydrosim.mesh.state import build_mesh, mesh_key
from hydrosim.hydro import partition as partition_module
from hydrosim.terrain.generators import _PIT_RHO, _PIT_SIGMA
from hydrosim.terrain.state import build_terrain, terrain_key

MESH_R = 1000.0
MESH_r = 50.0


@pytest.fixture(scope="module")
def mesh(tmp_path_factory: pytest.TempPathFactory):
    """Built inside a temp CWD: the mesh cache is CWD-relative, and module-scoped
    fixtures run before the function-scoped isolated_cache chdir below."""
    previous = os.getcwd()
    os.chdir(tmp_path_factory.mktemp("mesh_cache"))
    try:
        return build_mesh(MeshConfig(mesh_seed=0, r=MESH_r, R=MESH_R))
    finally:
        os.chdir(previous)


@pytest.fixture(scope="module")
def fine_mesh(tmp_path_factory: pytest.TempPathFactory):
    """r = 15 m (~9k points, ~6 s cold): cone_pit's sub-sea disc has radius ~0.04 R
    = 40 m, which the default r = 50 m test mesh resolves as only 1-3 vertices.
    Same temp-CWD isolation as `mesh`."""
    previous = os.getcwd()
    os.chdir(tmp_path_factory.mktemp("fine_mesh_cache"))
    try:
        return build_mesh(MeshConfig(mesh_seed=0, r=15.0, R=MESH_R))
    finally:
        os.chdir(previous)


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Terrain cache is CWD-relative; keep test writes out of the repo's cache/."""
    monkeypatch.chdir(tmp_path)


# --- Tier 1: Build Step 3 acceptance -------------------------------------------


@pytest.mark.parametrize("sea_level", [0.0, 200.0])
def test_cone_ocean_is_everything_below_sea_level(mesh, sea_level):
    """The cone is monotone in rho with no pits, so every below-sea-level vertex
    connects to the ring: the Dirichlet set is exactly {z < sea_level}."""
    terrain = build_terrain(mesh, TerrainConfig(generator="cone"))
    part = build_partition(mesh, terrain, PartitionConfig(sea_level=sea_level))

    np.testing.assert_array_equal(part.dirichlet, terrain.z < sea_level)
    assert part.dirichlet[: mesh.n_ring].all()
    assert part.active_idx.size > 0


def test_endorheic_basin_stays_active(fine_mesh):
    """cone_pit's pit dips below sea level but is ringed by dry land, so it must
    stay active (DECISIONS #4: endorheic, fills from rain), while every other
    below-sea-level vertex is ring-connected ocean."""
    terrain = build_terrain(fine_mesh, TerrainConfig(generator="cone_pit"))
    part = build_partition(fine_mesh, terrain, PartitionConfig(sea_level=0.0))
    x, y = fine_mesh.points[:, 0], fine_mesh.points[:, 1]
    d_pit = np.hypot(x - _PIT_RHO * MESH_R, y)

    pit_centre = np.argmin(d_pit)
    assert terrain.z[pit_centre] < 0.0
    assert not part.dirichlet[pit_centre]

    endorheic = (terrain.z < 0.0) & ~part.dirichlet
    # A multi-vertex basin (15-18 vertices across seeds 0-2 at r = 15 m), so the
    # flood fill is exercised inside the basin, not just on one isolated vertex.
    assert endorheic.sum() >= 10
    # Sub-sea radius is ~0.71 sigma (1 - rho = 0.9 g at rho ~ 0.3); 1.5 sigma bounds it.
    pit_radius = 1.5 * _PIT_SIGMA * MESH_R
    assert np.all(d_pit[endorheic] < pit_radius)

    # Everything below sea level outside the pit is ocean.
    below = terrain.z < 0.0
    assert part.dirichlet[below & (d_pit >= pit_radius)].all()


def test_masks_are_consistent(mesh):
    terrain = build_terrain(mesh, TerrainConfig(generator="cone_pit"))
    part = build_partition(mesh, terrain, PartitionConfig())
    indptr, indices = mesh.csr_pattern
    n = len(mesh.points)

    n_active = part.active_idx.size
    assert np.all(np.diff(part.active_idx) > 0)
    np.testing.assert_array_equal(
        part.full_to_active[part.active_idx], np.arange(n_active)
    )
    assert np.all(part.full_to_active[part.dirichlet] == -1)
    np.testing.assert_array_equal(np.flatnonzero(~part.dirichlet), part.active_idx)

    # Independent per-row loop rather than the vectorised np.repeat in the code.
    expected = np.empty(len(indices), dtype=bool)
    for i in range(n):
        for pos in range(indptr[i], indptr[i + 1]):
            expected[pos] = not (part.dirichlet[i] and part.dirichlet[indices[pos]])
    np.testing.assert_array_equal(part.active_edge_mask, expected)

    assert mesh.interior_mask[part.active_idx].all()


def test_partition_key_inherits_upstream_keys(mesh):
    terrain = build_terrain(mesh, TerrainConfig())
    config = PartitionConfig()
    base = partition_key(terrain, config)

    assert partition_key(terrain, PartitionConfig()) == base
    assert partition_key(terrain, PartitionConfig(sea_level=10.0)) != base

    # Any Tier B change (and, through it, Tier A) must change the Tier C key.
    other_terrain = dataclasses.replace(
        terrain, key=terrain_key(mesh, TerrainConfig(relief=500.0))
    )
    assert partition_key(other_terrain, config) != base

    other_mesh = dataclasses.replace(
        mesh, key=mesh_key(dataclasses.replace(mesh.config, mesh_seed=1))
    )
    other_terrain = dataclasses.replace(
        terrain, key=terrain_key(other_mesh, TerrainConfig())
    )
    assert partition_key(other_terrain, config) != base

    assert {f.name for f in dataclasses.fields(PartitionConfig)} == {"sea_level"}


def test_partition_key_includes_code_version(mesh, monkeypatch: pytest.MonkeyPatch):
    """A partition-code change (signalled by bumping the version) must change the
    key even though PartitionConfig is unchanged."""
    terrain = build_terrain(mesh, TerrainConfig())
    base = partition_key(terrain, PartitionConfig())
    monkeypatch.setattr(
        partition_module,
        "_PARTITION_CODE_VERSION",
        partition_module._PARTITION_CODE_VERSION + 1,
    )
    assert partition_key(terrain, PartitionConfig()) != base


# --- Tier 2: closed-form flood fill --------------------------------------------


def _chain_csr(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Path graph 0-1-...-(n-1) as a symmetric CSR pattern."""
    neighbours = [[j for j in (i - 1, i + 1) if 0 <= j < n] for i in range(n)]
    indptr = np.concatenate([[0], np.cumsum([len(nb) for nb in neighbours])])
    indices = np.concatenate(neighbours)
    return indptr, indices


@pytest.mark.parametrize(
    "z2, expected",
    [
        # Dry barrier at 2: 3 and 4 are below sea level but endorheic.
        (1.0, [True, True, False, False, False]),
        # Exactly at sea level is dry (strict <), so still a barrier.
        (0.0, [True, True, False, False, False]),
        # Barrier submerged: the whole chain is ocean.
        (-0.5, [True, True, True, True, True]),
    ],
)
def test_ocean_mask_chain(z2, expected):
    indptr, indices = _chain_csr(5)
    z = np.array([-1.0, -1.0, z2, -1.0, -1.0])

    mask = ocean_mask(indptr, indices, z, 0.0, np.array([0]))

    np.testing.assert_array_equal(mask, expected)


# --- Tier 3: contracts ---------------------------------------------------------


def test_dry_ring_raises(mesh):
    """sea_level at or below the ring bed (-ring_depth) leaves the ring dry."""
    terrain = build_terrain(mesh, TerrainConfig(ring_depth=150.0))
    with pytest.raises(ValueError, match="ring must be wet"):
        build_partition(mesh, terrain, PartitionConfig(sea_level=-150.0))


def test_terrain_from_other_mesh_raises(mesh):
    """Equal-N terrain from a different mesh must not silently partition."""
    terrain = build_terrain(mesh, TerrainConfig())
    foreign = dataclasses.replace(
        terrain,
        key=terrain_key(
            dataclasses.replace(
                mesh, key=mesh_key(dataclasses.replace(mesh.config, mesh_seed=1))
            ),
            TerrainConfig(),
        ),
    )
    with pytest.raises(ValueError, match="not built on this mesh"):
        build_partition(mesh, foreign, PartitionConfig())


def test_all_ocean_raises(mesh):
    terrain = build_terrain(mesh, TerrainConfig(relief=1000.0))
    with pytest.raises(ValueError, match="floods the whole domain"):
        build_partition(mesh, terrain, PartitionConfig(sea_level=1001.0))
