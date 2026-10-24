import dataclasses
from pathlib import Path

import numpy as np
import pytest

from hydrosim.config import TerrainConfig
from hydrosim.mesh.state import mesh_key
from hydrosim.terrain import state as terrain_state
from hydrosim.terrain.envelope import smoothstep_down
from hydrosim.terrain.generators import GENERATORS, cone, cone_lake, cone_pit, get_generator
from hydrosim.terrain.state import build_terrain, terrain_key

MESH_R = 1000.0


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Terrain cache is CWD-relative; keep test writes out of the repo's cache/."""
    monkeypatch.chdir(tmp_path)


# --- Tier 1: Build Step 2 acceptance -------------------------------------------


def test_ring_below_sea_level(mesh):
    """Ring bed must be wet (DECISIONS #4): z < 0 on every ring vertex, and exactly
    -ring_depth since the ring (rho = 1) lies beyond envelope_outer. Sea level is a
    Tier C parameter defaulting to 0; this holds for any sea level > -ring_depth."""
    config = TerrainConfig()
    z = build_terrain(mesh, config).z

    ring_z = z[: mesh.n_ring]
    assert np.all(ring_z < 0.0)
    np.testing.assert_allclose(ring_z, -config.ring_depth)


def test_cone_shape(mesh):
    """Monotone non-increasing in rho (no pits), peak at the vertex nearest the
    centre, and crosses z = 0 somewhere so a coastline exists."""
    z = build_terrain(mesh, TerrainConfig()).z
    rho = np.hypot(mesh.points[:, 0], mesh.points[:, 1]) / MESH_R

    order = np.argsort(rho, kind="stable")
    assert np.all(np.diff(z[order]) <= 1e-9)
    assert np.argmax(z) == np.argmin(rho)
    assert z.max() > 0.0 > z.min()


def test_terrain_key_inherits_mesh_key(mesh):
    config = TerrainConfig()
    base = terrain_key(mesh, config)

    assert terrain_key(mesh, TerrainConfig()) == base

    # Any Tier A change must invalidate Tier B, with terrain config held fixed.
    other_mesh = dataclasses.replace(
        mesh, key=mesh_key(dataclasses.replace(mesh.config, mesh_seed=1))
    )
    assert terrain_key(other_mesh, config) != base

    # ...and so must any Tier B field.
    changes = {
        "generator": "other",
        "terrain_seed": 1,
        "relief": 500.0,
        "ring_depth": 100.0,
        "envelope_inner": 0.5,
        "envelope_outer": 0.9,
    }
    assert set(changes) == {f.name for f in dataclasses.fields(TerrainConfig)}
    for name, value in changes.items():
        changed = dataclasses.replace(config, **{name: value})
        assert terrain_key(mesh, changed) != base, name


def test_terrain_key_includes_code_version(mesh, monkeypatch: pytest.MonkeyPatch):
    """A generator-code change (signalled by bumping the version) must invalidate
    cached terrain even though TerrainConfig is unchanged."""
    base = terrain_key(mesh, TerrainConfig())
    monkeypatch.setattr(
        terrain_state, "_TERRAIN_CODE_VERSION", terrain_state._TERRAIN_CODE_VERSION + 1
    )
    assert terrain_key(mesh, TerrainConfig()) != base


# --- Tier 2: closed-form values -----------------------------------------------


def test_smoothstep_down_closed_form():
    rho = np.array([0.0, 0.6, 0.6875, 0.775, 0.95, 1.0])
    # t = 0.25 at rho = 0.6875: 1 - (3/16 - 2/64) = 0.84375.
    expected = np.array([1.0, 1.0, 0.84375, 0.5, 0.0, 0.0])
    np.testing.assert_allclose(smoothstep_down(rho, 0.6, 0.95), expected)


@pytest.mark.parametrize("inner, outer", [(0.0, 0.5), (0.6, 0.6), (0.9, 0.5)])
def test_smoothstep_down_rejects_bad_bounds(inner, outer):
    with pytest.raises(ValueError):
        smoothstep_down(np.array([0.5]), inner, outer)


def test_cone_closed_form():
    """Default config (relief 1000, ring_depth 150, envelope 0.6 -> 0.95). At the
    envelope midpoint rho = 0.775: m = 0.5, f = 0.225, so
    z = 1000 * 0.225 * 0.5 - 150 * 0.5 = 37.5. Off-axis point checks radial symmetry."""
    R = 1000.0
    s = 0.775 * R / np.sqrt(2.0)
    x = np.array([0.0, 775.0, s, R])
    y = np.array([0.0, 0.0, s, 0.0])

    z = cone(x, y, R, TerrainConfig(), np.random.default_rng(0))

    np.testing.assert_allclose(z, [1000.0, 37.5, 37.5, -150.0])


def test_cone_pit_closed_form():
    """Default config. Pit centre (0.3R, 0): m = 1, f = 0.7 - 0.9 = -0.2, so
    z = -200. Mirror point (-0.3R, 0) is d = 0.6 = 10 sigma from the pit, where the
    Gaussian is e^-50 ~ 0, so it is the plain cone: z = 700. Ring point: -150."""
    R = 1000.0
    x = np.array([300.0, -300.0, -R])
    y = np.array([0.0, 0.0, 0.0])

    z = cone_pit(x, y, R, TerrainConfig(), np.random.default_rng(0))

    np.testing.assert_allclose(z, [-200.0, 700.0, -150.0])


def test_cone_lake_closed_form():
    """Default config. Lake centre (0.45R, 0): m = 1, f = 0.55 - 0.228 = 0.322, so
    z = 322. Mirror point (-0.45R, 0) is d = 0.9 = 7.5 sigma away (Gaussian ~e^-28):
    the plain cone, z = 550."""
    R = 1000.0
    z = cone_lake(np.array([450.0, -450.0]), np.zeros(2), R, TerrainConfig(), np.random.default_rng(0))
    np.testing.assert_allclose(z, [322.0, 550.0])


def test_cone_lake_is_a_closed_basin(mesh):
    """The lowest vertex within sigma of the dent centre is a strict local minimum
    (the dent really closes on the cone slope; on the slope its bottom sits downhill
    of the Gaussian's centre), and above sea level."""
    x, y = mesh.points.T
    z = cone_lake(x, y, MESH_R, TerrainConfig(), np.random.default_rng(0))
    near = np.flatnonzero((x - 0.45 * MESH_R) ** 2 + y**2 < (0.12 * MESH_R) ** 2)  # the rim is ~0.15R out
    c = int(near[np.argmin(z[near])])
    indptr, indices = mesh.csr_pattern
    assert np.all(z[indices[indptr[c]:indptr[c + 1]]] > z[c]) and z[c] > 0.0


# --- Tier 3: contracts ---------------------------------------------------------


def test_build_terrain_cache_round_trip(mesh, monkeypatch: pytest.MonkeyPatch):
    config = TerrainConfig()
    first = build_terrain(mesh, config)

    def fail(*args, **kwargs):
        raise AssertionError("generator called on what should be a cache hit")

    monkeypatch.setitem(GENERATORS, "cone", fail)
    second = build_terrain(mesh, config)

    assert np.array_equal(first.z, second.z)
    assert second.key == first.key


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ring_depth": 0.0},
        {"ring_depth": -10.0},
        {"envelope_outer": 1.2},
        {"envelope_inner": 0.95, "envelope_outer": 0.6},
    ],
)
def test_terrain_config_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        TerrainConfig(**kwargs)


def test_unknown_generator_raises(mesh):
    with pytest.raises(ValueError, match="unknown terrain generator"):
        get_generator("nope")
    with pytest.raises(ValueError):
        build_terrain(mesh, TerrainConfig(generator="nope"))
