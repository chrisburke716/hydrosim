"""The numba kernels against the numpy reference (build step 7).

hydro.kernel claims bit-identity with edge_conductance + stable_dt + advective_dt +
step, not closeness, so every comparison here is exact. A plausible kernel bug
(wrong tie rule, wrong donor, a sum in a different order) would still conserve
mass and pass the step-4/5 acceptance tests, which is why this oracle exists.
"""
import os

import numpy as np
import pytest
from numba import njit

from hydrosim.config import HydroConfig, PartitionConfig, TerrainConfig
from hydrosim.hydro import kernel
from hydrosim.hydro.conductance import _SQRT_S_EPS, edge_conductance
from hydrosim.hydro.partition import build_partition
from hydrosim.hydro.rain import UniformRain
from hydrosim.hydro.stepper import (
    Problem,
    Simulation,
    advective_dt,
    free_surface,
    initial_h,
    stable_dt,
    step,
)
from hydrosim.terrain.state import build_terrain


@pytest.fixture(scope="module")
def wet_state(mesh, tmp_path_factory):
    """cone_pit on the r = 50 m mesh after 1 h at 50 mm/hr (sheet flow, coast
    outflow), then every third active cell dried (wet/dry fronts) and the pit
    flooded flat to eta = 0 (exact wet-wet ties, K at the cap)."""
    previous = os.getcwd()
    os.chdir(tmp_path_factory.mktemp("terrain_cache"))
    try:
        terrain = build_terrain(mesh, TerrainConfig(generator="cone_pit"))
        partition = build_partition(mesh, terrain, PartitionConfig(sea_level=0.0))
        problem = Problem.from_tiers(mesh, terrain, partition)
    finally:
        os.chdir(previous)
    config = HydroConfig(rain_mm_hr=50.0)
    sim = Simulation(problem, config, UniformRain(50.0, 600.0), 600.0, backend="numpy")
    for _ in range(6):
        sim.advance()
    h = sim.h.copy()
    act = problem.active_idx
    h[act[::3]] = 0.0
    pit = ~problem.dirichlet & (problem.z < 0.0)
    h[pit] = -problem.z[pit]
    return problem, h


def _reference(problem, h, config, rain_rate, dt_scale):
    eta = free_surface(problem, h)
    flow = edge_conductance(
        eta, h, problem.rows, problem.indices, problem.d, problem.edge_mask, config
    )
    bound = stable_dt(problem, flow.K, config.cfl)
    adv = advective_dt(problem, flow.v, config.cfl)
    dt = dt_scale * min(bound, adv)
    h_new, fl = step(problem, h, eta, flow.K, rain_rate, dt)
    net_q_out = fl.Q_out
    return flow.K, bound, adv, dt, h_new, fl.n_limited, net_q_out


def _kernels(problem, h, config, rain_rate, dt):
    e = problem.edges
    K_e, d_eta_e = np.empty(len(e.ei)), np.empty(len(e.ei))
    bound, adv = kernel.edge_bounds(
        h, problem.z, problem.dirichlet, problem.sea_level, problem.A, problem.active_idx,
        problem.indptr, problem.w, e.ei, e.ej, e.d, e.entry_edge, config.manning_n,
        config.K_max, kernel.FLOOR_CODES[config.floor_mode], config.h_min, _SQRT_S_EPS,
        config.cfl, K_e, d_eta_e,
    )
    net, h_new = np.empty(len(h)), np.empty(len(h))
    n_limited = kernel.edge_flux(
        h, problem.A, problem.active_idx, problem.indptr, problem.indices, problem.w,
        e.entry_edge, e.entry_sign, K_e, d_eta_e, rain_rate, dt, net, h_new,
    )
    return K_e, bound, adv, h_new, n_limited, float(np.sum(net[problem.dirichlet]))


@pytest.mark.parametrize("floor_mode", ["none", "hard", "ramp"])
@pytest.mark.parametrize("dt_scale", [1.0, 200.0])
def test_kernel_matches_reference_exactly(wet_state, floor_mode, dt_scale):
    """Same K (at both directed entries), bounds, h_new, Q_out and n_limited, bit for
    bit. dt_scale = 200 oversteps the bounds (the flooded pit at K_max sets them;
    the limiter needs ~100x to engage on the hillslopes) so the limiter acts."""
    problem, h = wet_state
    config = HydroConfig(floor_mode=floor_mode, h_min=5e-3)
    rain_rate = np.random.default_rng(0).uniform(0.0, 1e-5, problem.active_idx.size)
    K_ref, bound_ref, adv_ref, dt, h_ref, lim_ref, q_out_ref = _reference(
        problem, h, config, rain_rate, dt_scale
    )
    K_e, bound, adv, h_new, lim, q_out = _kernels(problem, h, config, rain_rate, dt)

    entry = problem.edges.entry_edge
    on = entry >= 0
    np.testing.assert_array_equal(K_e[entry[on]], K_ref[on])
    assert np.all(K_ref[~on] == 0.0)
    assert K_e.max() == config.K_max and np.any((K_e > 0) & (K_e < config.K_max))
    assert (bound, adv) == (bound_ref, adv_ref)
    np.testing.assert_array_equal(h_new, h_ref)
    assert q_out == q_out_ref and q_out > 0.0
    assert lim == lim_ref
    assert (lim > 0) == (dt_scale > 1.0)


def test_kernel_lake_at_rest_is_exact(fine_mesh, tmp_path, monkeypatch):
    """The step-4 well-balanced state through the kernels: a flat lake at eta = 0,
    dry land, no rain gives exactly zero flux."""
    monkeypatch.chdir(tmp_path)
    terrain = build_terrain(fine_mesh, TerrainConfig(generator="cone_pit"))
    partition = build_partition(fine_mesh, terrain, PartitionConfig(sea_level=0.0))
    problem = Problem.from_tiers(fine_mesh, terrain, partition)
    lake = ~partition.dirichlet & (terrain.z < 0.0)
    h = initial_h(problem)
    h[lake] = -terrain.z[lake]
    config = HydroConfig()
    K_e, bound, _, h_new, lim, q_out = _kernels(
        problem, h, config, np.zeros(problem.active_idx.size), 1.0
    )
    assert K_e.max() == config.K_max
    np.testing.assert_array_equal(h_new, h)
    assert q_out == 0.0 and lim == 0


def test_backends_give_identical_trajectories(wet_state):
    """A dry-start hour (ramp, sheet flow, outflow) through Simulation on both
    backends: every Frame field equal."""
    problem, _ = wet_state
    config = HydroConfig(rain_mm_hr=50.0, cfl=1.0)  # cfl 1: the limiter engages
    sims = [
        Simulation(problem, config, UniformRain(50.0, 600.0), 600.0, backend=b)
        for b in ("numpy", "numba")
    ]
    for _ in range(6):
        a, b = (s.advance() for s in sims)
        np.testing.assert_array_equal(a.h, b.h)
        for name in ("storage", "cum_in", "cum_out", "n_steps", "dt_bound_min",
                     "adv_bound_min", "max_dt", "max_limited", "max_dhdt", "dq_rel",
                     "dq_rel_window"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
    assert b.max_limited > 0


@njit
def _numba_cbrt(x, out):
    for i in range(len(x)):
        out[i] = np.cbrt(x[i])


def test_numba_cbrt_matches_numpy():
    """Bit-identity rests on numba's np.cbrt being libm cbrt, as numpy's is: numba
    lowers it as pow(x, 1/3) under a local fastmath flag that LLVM rewrites to cbrt.
    pow(x, 1/3) itself differs in ~half of all last bits, so this fails loudly on any
    platform where the rewrite doesn't happen. Spans the floored-depth range (h_f^2
    from ~1e-30 up) and beyond."""
    rng = np.random.default_rng(0)
    x = np.concatenate([10.0 ** rng.uniform(-30, 4, 200_000), [0.0, 1e-300, 5e-324, 1.0, 8.0]])
    out = np.empty_like(x)
    _numba_cbrt(x, out)
    np.testing.assert_array_equal(out, np.cbrt(x))


def test_edge_list_maps_entries_to_their_edge(wet_state):
    """Each active CSR entry maps to the edge with its endpoints (either order) and
    the sign says which; each edge is hit by exactly two entries."""
    problem, _ = wet_state
    e = problem.edges
    on = np.flatnonzero(e.entry_edge >= 0)
    np.testing.assert_array_equal(on, np.flatnonzero(problem.edge_mask))
    k = e.entry_edge[on]
    r, c = problem.rows[on], problem.indices[on]
    fwd = e.entry_sign[on] > 0
    np.testing.assert_array_equal(np.where(fwd, r, c), e.ei[k])
    np.testing.assert_array_equal(np.where(fwd, c, r), e.ej[k])
    assert np.all(e.ei < e.ej)
    np.testing.assert_array_equal(np.bincount(k, minlength=len(e.ei)), 2)
    np.testing.assert_array_equal(e.d, problem.d[on][fwd])


def test_edge_list_rejects_asymmetric_mask():
    rows = np.array([0, 1])
    indices = np.array([1, 0])
    with pytest.raises(ValueError):
        kernel.build_edge_list(rows, indices, np.ones(2), np.array([True, False]), 2)
