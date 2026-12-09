"""Accumulation diagnostic (build step 9): routing on the priority-flood surface,
the triangular solve, catchments, and the comparison against the sim's discharge."""
import os

import numpy as np
import pytest

from hydrosim.config import HydroConfig, PartitionConfig, TerrainConfig
from hydrosim.diagnostics import accumulation as acc
from hydrosim.diagnostics.depressions import flood_tree, priority_flood
from hydrosim.hydro import steady
from hydrosim.hydro.partition import build_partition, ocean_mask
from hydrosim.hydro.rain import UniformRain, mm_per_hr_to_m_per_s
from hydrosim.hydro.stepper import Problem, Simulation, discharge, initial_h
from hydrosim.terrain.generators import _dented_cone
from hydrosim.terrain.state import build_terrain

from test_depressions import path_csr

RAIN_MM_HR = 10.0
RAIN = mm_per_hr_to_m_per_s(RAIN_MM_HR)


def _csr(nbrs: list[list[int]]):
    indptr = np.concatenate([[0], np.cumsum([len(a) for a in nbrs])])
    return indptr, np.array([j for a in nbrs for j in a], dtype=np.int64)


def _in_tmp(tmp_path_factory, name, build):
    """Build tier objects inside a temp CWD (module fixtures run before any
    function-scoped chdir; the terrain cache is CWD-relative)."""
    previous = os.getcwd()
    os.chdir(tmp_path_factory.mktemp(name))
    try:
        return build()
    finally:
        os.chdir(previous)


def _run_to_steady(problem: Problem, config: HydroConfig, tol: float, t_max_hr: float):
    """Advance in 10-minute frames until the ~1 h mass imbalance drops below tol;
    returns the final depth. Fails the test if t_max_hr passes first."""
    sim = Simulation(
        problem, config, UniformRain(config.rain_mm_hr, config.rain_ramp_s), 600.0,
        h0=initial_h(problem, config.prefill),
    )
    cum_in, cum_out = [0.0], [0.0]
    w = steady.window_frames(600.0)
    for _ in range(int(t_max_hr * 6)):
        frame = sim.advance()
        cum_in.append(frame.cum_in)
        cum_out.append(frame.cum_out)
        if steady.mass_imbalance_window(np.array(cum_in), np.array(cum_out), w)[-1] < tol:
            return frame.h
    pytest.fail(f"not steady to {tol} within {t_max_hr} h")


@pytest.fixture(scope="module")
def cone_steady(mesh, tmp_path_factory):
    """cone at 10 mm/hr, dry start, run to mass imbalance < 1e-5 (~1.5 h, < 1 s)."""
    def build():
        terrain = build_terrain(mesh, TerrainConfig(generator="cone"))
        partition = build_partition(mesh, terrain, PartitionConfig())
        return Problem.from_tiers(mesh, terrain, partition)

    problem = _in_tmp(tmp_path_factory, "cone", build)
    config = HydroConfig(rain_mm_hr=RAIN_MM_HR)
    return problem, config, _run_to_steady(problem, config, 1e-5, 12.0)


@pytest.fixture(scope="module")
def lake_steady(mesh):
    """A cone with a wide Gaussian dent at rho = 0.4 (sigma 0.15 R, depth 0.6), so
    the 50 m test mesh resolves its closed basin as ~18 vertices (cone_lake's dent
    is scaled for R = 25 km and is one vertex here). Prefilled, run to mass
    imbalance < 1e-4 (~2 h, ~3 s)."""
    x, y = mesh.points.T
    z = _dented_cone(x, y, mesh.config.R, TerrainConfig(), 0.4, 0.15, 0.6)
    indptr, indices = mesh.csr_pattern
    ring = np.zeros(len(z), dtype=bool)
    ring[: mesh.n_ring] = True
    dirichlet = ocean_mask(indptr, indices, z, 0.0, ring)
    problem = Problem.from_arrays(mesh.points, z, mesh.A, indptr, indices, mesh.w, dirichlet, 0.0)
    config = HydroConfig(rain_mm_hr=RAIN_MM_HR, prefill=True)
    return problem, config, _run_to_steady(problem, config, 1e-4, 12.0)


# --- Tier 1: Build Step 9 acceptance ---------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_accumulation_conserves_rain(mesh, tmp_path_factory, seed):
    """Every unit of rain reaches the ocean exactly once: the accumulation arriving
    at Dirichlet vertices equals the rain over the active set, to roundoff, on real
    (ridged, many-basin) terrain."""
    def build():
        cfg = TerrainConfig(generator="ridged", base_wavelength=600.0, octaves=3, terrain_seed=seed)
        terrain = build_terrain(mesh, cfg)
        return Problem.from_tiers(mesh, terrain, build_partition(mesh, terrain, PartitionConfig()))

    problem = _in_tmp(tmp_path_factory, f"ridged{seed}", build)
    state = acc.build_accumulation(problem, RAIN)
    assert state.basins.max() >= 0  # the terrain does route through filled basins
    total = state.source.sum()
    assert state.a[problem.dirichlet].sum() == pytest.approx(total, rel=1e-12)
    assert state.area[problem.dirichlet].sum() == pytest.approx(
        problem.A[problem.active_idx].sum(), rel=1e-12
    )


def test_steady_discharge_is_accumulation_under_its_own_routing(cone_steady):
    """At steady state the sim's per-vertex through-flow is the accumulation of rain
    routed by the sim's own flux shares: a check of the triangular solve against
    the solver, independent of the priority flood."""
    problem, config, h = cone_steady
    q = discharge(problem, h, config)
    flow = acc.throughflow(problem, h, config)
    a = acc.accumulate(acc.discharge_routing(problem, q), np.where(problem.dirichlet, 0.0, problem.A * RAIN))
    act = problem.active_idx
    np.testing.assert_allclose(a[act], flow[act], rtol=1e-8)


def test_agrees_through_lake_outlet_diverges_inside(lake_steady):
    """DECISIONS #8: discharge and accumulation agree in channels and diverge in
    lakes. Through the lake's boundary the sim carries what accumulation routes out
    of it (to 3%: their upstream areas differ along divides, MFD on the fill surface
    vs Manning on eta). Inside the lake the sim spreads flow over the surface while
    accumulation runs it down the flood tree, so per-vertex ratios scatter far more
    than on the open slopes."""
    problem, config, h = lake_steady
    state = acc.build_accumulation(problem, RAIN)
    lake = state.basins == 0
    assert lake.sum() >= 10 and state.basins.max() == 0
    q = discharge(problem, h, config)
    assert acc.sim_region_outflow(problem, q, lake) == pytest.approx(
        acc.routed_region_outflow(state.routing, state.a, lake), rel=0.03
    )
    flow = acc.throughflow(problem, h, config)
    open_slope = ~problem.dirichlet & ~lake

    def median_log_ratio(mask):
        return np.median(np.abs(np.log10(flow[mask] / state.a[mask])))

    inside, outside = median_log_ratio(lake), median_log_ratio(open_slope)
    assert inside > 3.0 * outside


# --- Tier 2: closed form ---------------------------------------------------------


def test_flood_tree_closed_form():
    """The step-8 path graph (outlet 0, dips at 2-5 and 7, isolated 9): pop order
    climbs the levels from the outlet, each vertex's parent is the vertex that
    reached it, and ties (2-5 all at level 5) pop in index order."""
    z = np.array([0.0, 5, 2, 4, 1, 3, 7, 2, 8, 0])
    indptr, indices = path_csr(9)
    indptr = np.append(indptr, indptr[-1])
    seeds = np.zeros(10, dtype=bool)
    seeds[0] = True
    fill, order, parent = flood_tree(z, indptr, indices, seeds)
    np.testing.assert_array_equal(fill, [0, 5, 5, 5, 5, 5, 7, 7, 8, np.inf])
    np.testing.assert_array_equal(order, [0, 1, 2, 3, 4, 5, 6, 7, 8])
    np.testing.assert_array_equal(parent, [-1, 0, 1, 2, 3, 4, 5, 6, 7, -1])


def test_flood_tree_parent_is_first_popped_neighbour():
    """A vertex reachable from two outlets at different levels takes the lower one
    as parent (it pops first); its fill is its own z either way."""
    # 0 (seed, z 0) - 2 (z 5) - 1 (seed, z 3)
    indptr, indices = _csr([[2], [2], [0, 1]])
    fill, order, parent = flood_tree(np.array([0.0, 3, 5]), indptr, indices,
                                     np.array([True, True, False]))
    np.testing.assert_array_equal(order, [0, 1, 2])
    assert parent[2] == 0 and fill[2] == 5.0


def test_mfd_fractions_closed_form():
    """A star: centre 0 (surface 10) with neighbours 1-4 at 8, 9, 10, 12 and edge
    weights 1, 2, 3, 4. Only strictly lower neighbours receive, in proportion to
    w * drop: 1 * 2 = 2 and 2 * 1 = 2, so half each; 3 (level) and 4 (higher) get
    nothing. The leaves are sinks."""
    indptr, indices = _csr([[1, 2, 3, 4], [0], [0], [0], [0]])
    w = np.array([1.0, 2, 3, 4, 1, 2, 3, 4])
    surface = np.array([10.0, 8, 9, 10, 12])
    sinks = np.array([False, True, True, True, True])
    r = acc.routing(surface, np.array([1, 2, 0, 3, 4]), np.array([1, -1, -1, -1, -1]),
                    indptr, indices, w, sinks)
    got = {(int(s), int(d)): f for s, d, f in zip(r.src, r.dst, r.frac)}
    assert got == {(0, 1): 0.5, (0, 2): 0.5}


def test_flat_routes_to_parent():
    """A vertex with no strictly lower neighbour sends everything to its parent."""
    indptr, indices = _csr([[1], [0, 2], [1]])
    surface = np.array([0.0, 5, 5])  # 2 is level with 1 (a filled lake)
    r = acc.routing(surface, np.array([0, 1, 2]), np.array([-1, 0, 1]), indptr, indices,
                    np.ones(4), np.array([True, False, False]))
    got = sorted((int(s), int(d), f) for s, d, f in zip(r.src, r.dst, r.frac))
    assert got == [(1, 0, 1.0), (2, 1, 1.0)]


def test_accumulate_closed_form():
    """Hand DAG, unit sources on 1-5, sink 0:
         5 -> 3 (1/2), 5 -> 4 (1/2);  4 -> 3 (1/4), 4 -> 2 (3/4);
         3 -> 1;  2 -> 1 (1/2), 2 -> 0 (1/2);  1 -> 0.
    a5 = 1; a4 = 1 + 1/2 = 1.5; a3 = 1 + 1/2 + 1.5/4 = 1.875;
    a2 = 1 + 1.5 * 3/4 = 2.125; a1 = 1 + 1.875 + 2.125/2 = 3.9375;
    a0 = 3.9375 + 2.125/2 = 5 (all the rain)."""
    r = acc.Routing(
        src=np.array([5, 5, 4, 4, 3, 2, 2, 1]),
        dst=np.array([3, 4, 3, 2, 1, 1, 0, 0]),
        frac=np.array([0.5, 0.5, 0.25, 0.75, 1.0, 0.5, 0.5, 1.0]),
        order=np.array([0, 1, 2, 3, 4, 5]),
        n=6,
    )
    a = acc.accumulate(r, np.array([0.0, 1, 1, 1, 1, 1]))
    np.testing.assert_allclose(a, [5.0, 3.9375, 2.125, 1.875, 1.5, 1.0], rtol=1e-15)


def test_catchments_closed_form():
    """Two outlets (0, 1); the tree 2 -> 0, 3 -> 2, 4 -> 1 gives catchments {2, 3}
    (area 3 + 4 = 7, label 0) and {4} (area 5, label 1)."""
    labels, outlets = acc.catchments(
        np.array([0, 1, 2, 4, 3]), np.array([-1, -1, 0, 2, 1]),
        np.array([True, True, False, False, False]), np.array([0.0, 0, 3, 4, 5]),
    )
    np.testing.assert_array_equal(labels, [-1, -1, 0, 0, 1])
    np.testing.assert_array_equal(outlets, [0, 1])


# --- Tier 3: contracts -----------------------------------------------------------


def test_priority_flood_is_flood_tree_fill(lake_steady):
    problem = lake_steady[0]
    z, seeds = problem.z, problem.dirichlet
    np.testing.assert_array_equal(
        priority_flood(z, problem.indptr, problem.indices, seeds),
        flood_tree(z, problem.indptr, problem.indices, seeds)[0],
    )


def test_routing_contract(lake_steady):
    """Fractions sum to 1 per routing vertex, every edge runs to an earlier vertex
    in the order, catchments cover every active vertex, and a rebuild is
    identical."""
    problem = lake_steady[0]
    state = acc.build_accumulation(problem, RAIN)
    r = state.routing
    sums = np.bincount(r.src, weights=r.frac, minlength=r.n)
    np.testing.assert_allclose(sums[problem.active_idx], 1.0, rtol=1e-14)
    assert np.all(sums[problem.dirichlet] == 0.0)
    pos = np.empty(r.n, dtype=np.int64)
    pos[r.order] = np.arange(r.n)
    assert np.all(pos[r.src] > pos[r.dst])
    assert np.all(state.catchments[problem.active_idx] >= 0)
    np.testing.assert_array_equal(acc.build_accumulation(problem, RAIN).a, state.a)
