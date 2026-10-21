import os
from pathlib import Path

import numpy as np
import pytest

from hydrosim.config import HydroConfig, PartitionConfig, TerrainConfig
from hydrosim.hydro.conductance import edge_conductance
from hydrosim.hydro.partition import build_partition
from hydrosim.hydro.rain import UniformRain, mm_per_hr_to_m_per_s
from hydrosim.hydro.stepper import Problem, free_surface, initial_h, run, stable_dt, step
from hydrosim.terrain.state import build_terrain


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Terrain cache is CWD-relative; keep test writes out of the repo's cache/."""
    monkeypatch.chdir(tmp_path)


def _cone_pit_problem(mesh) -> Problem:
    terrain = build_terrain(mesh, TerrainConfig(generator="cone_pit"))
    partition = build_partition(mesh, terrain, PartitionConfig(sea_level=0.0))
    return Problem.from_tiers(mesh, terrain, partition)


def _k_edge(problem: Problem, h: np.ndarray, K: float) -> np.ndarray:
    return edge_conductance(
        free_surface(problem, h), h, problem.rows, problem.indices, problem.edge_mask, K
    )


def _step(problem, h, K, rain, dt):
    """One substep from depth h with constant K (the run() inner loop, unrolled)."""
    eta = free_surface(problem, h)
    return step(problem, h, eta, _k_edge(problem, h, K), rain, dt)


@pytest.fixture(scope="module")
def dry_start_run(mesh, tmp_path_factory):
    """cone_pit, dry start, 50 mm/hr (default 600 s onset ramp) for 1 hour in
    10-minute frames. K = 50 gives a diffusive bound of ~7.3 s on the r = 50 m mesh;
    the ramp's t_ramp/10 = 60 s cap bounds the first, all-dry substeps (whose
    diffusive bound is infinite). Runoff reaches the coast well within the hour. Built in its own temp CWD for
    the same reason as conftest's meshes (module fixtures run before the autouse
    chdir)."""
    previous = os.getcwd()
    os.chdir(tmp_path_factory.mktemp("terrain_cache"))
    try:
        problem = _cone_pit_problem(mesh)
    finally:
        os.chdir(previous)
    config = HydroConfig(K=50.0, rain_mm_hr=50.0)
    result = run(problem, config, UniformRain(config.rain_mm_hr, config.rain_ramp_s), 3600.0, 600.0)
    return problem, config, result


# --- Tier 1: Build Step 4 acceptance -------------------------------------------


def test_mass_conservation(dry_start_run):
    """Rain in = storage change + outflow through Dirichlet edges, to roundoff, at
    every frame. Outflow is summed from the edge fluxes, not inferred from storage."""
    _, _, res = dry_start_run
    balance = (res.storage - res.storage[0]) - (res.cum_in - res.cum_out)
    assert np.all(np.abs(balance[1:]) <= 1e-12 * res.cum_in[1:])
    # The check must actually exercise the Dirichlet edges and the limiter.
    assert res.cum_out[-1] > 0.0
    assert res.max_limited.max() > 0


def test_well_balanced_lake_at_rest(fine_mesh):
    """A flat lake (eta = 0) filling cone_pit's endorheic pit, dry land elsewhere,
    no rain: every flux is exactly zero, so 100 substeps leave h bit-identical.
    Bit-exact (not just to roundoff) because the lake is built as h = -z, and
    z + (-z) == 0 exactly; a general flat level c is flat only to ~1 ulp (see the
    fully-wet test)."""
    terrain = build_terrain(fine_mesh, TerrainConfig(generator="cone_pit"))
    partition = build_partition(fine_mesh, terrain, PartitionConfig(sea_level=0.0))
    problem = Problem.from_tiers(fine_mesh, terrain, partition)

    lake = ~partition.dirichlet & (terrain.z < 0.0)
    assert lake.sum() >= 10
    h = np.where(partition.dirichlet, -terrain.z, 0.0)  # sea_level = 0
    h[lake] = -terrain.z[lake]
    np.testing.assert_array_equal(free_surface(problem, h)[lake], 0.0)
    zero_rain = np.zeros(problem.active_idx.size)

    for _ in range(100):
        dt = stable_dt(problem, _k_edge(problem, h, 5000.0), 0.5)
        assert np.isfinite(dt)  # the lake conducts internally
        h_new, fluxes = _step(problem, h, 5000.0, zero_rain, dt)
        np.testing.assert_array_equal(h_new, h)
        assert fluxes.Q_out == 0.0
        h = h_new


def test_well_balanced_flat_surface_fully_wet(mesh):
    """Flat eta = c above every bed elevation (all active cells wet, h = c - z):
    on every active cell without a Dirichlet neighbour the net flux is zero to
    roundoff. With h stored, z + (c - z) is within ~1 ulp(c) of c, so the spurious
    depth change per step is bounded by cfl * (a couple of ulp(c)); c is chosen
    non-round so this really exercises rounding. (Cells next to the ocean
    legitimately drain, since c != sea level.)"""
    problem = _cone_pit_problem(mesh)
    act = problem.active_idx
    c = problem.z.max() + 10.123456789
    h = np.where(problem.dirichlet, problem.sea_level - problem.z, c - problem.z)
    K = 5000.0
    dt = stable_dt(problem, _k_edge(problem, h, K), 0.5)

    h_new, _ = _step(problem, h, K, np.zeros(act.size), dt)

    touches_ocean = np.zeros(len(h), dtype=bool)
    np.logical_or.at(touches_ocean, problem.rows, problem.dirichlet[problem.indices])
    interior = np.setdiff1d(act, np.flatnonzero(touches_ocean))
    assert interior.size > 0
    # Bound: |net| / A <= (sum_j w K / A) * max |eta_j - eta_i|, and the first factor
    # times dt is <= cfl = 0.5; |eta_j - eta_i| <= 2 ulp(c).
    bound = 0.5 * 2 * np.spacing(c)
    assert np.max(np.abs(h_new[interior] - h[interior])) <= bound


# --- Tier 2: closed form on a hand-built 3-vertex chain ------------------------
#
# Vertices 0 - 1 - 2, w = 2 on both edges, K = 10, A = [100, 50, -] m^2. Vertex 2 is
# Dirichlet with sea_level = 3 and bed -10, so with eta_1 = 3 the 1-2 edge is flat.


def _chain_problem(z0: float = 0.0) -> Problem:
    indptr = np.array([0, 1, 3, 4])
    indices = np.array([1, 0, 2, 1])
    return Problem.from_arrays(
        points=np.zeros((3, 2)),
        z=np.array([z0, 0.0, -10.0]),
        A=np.array([100.0, 50.0, np.nan]),
        indptr=indptr,
        indices=indices,
        w=np.full(4, 2.0),
        dirichlet=np.array([False, False, True]),
        sea_level=3.0,
    )


def test_flux_direction_and_magnitude():
    """eta = [5, 3], both wet: d eta/dt = w K (eta_j - eta_i) / A_i
    = 2*10*(3-5)/100 = -0.4 on cell 0 and 2*10*(5-3)/50 = +0.8 on cell 1.
    (A sign error would still conserve mass and be well-balanced.)"""
    problem = _chain_problem()
    h = np.array([5.0, 3.0, 13.0])  # eta = [5, 3, 3]
    dt = 1e-3  # small enough that the limiter does not engage
    h_new, fluxes = _step(problem, h, 10.0, np.zeros(2), dt)

    np.testing.assert_allclose((h_new[:2] - h[:2]) / dt, [-0.4, 0.8])
    assert h_new[2] == 13.0
    assert fluxes.Q_out == 0.0 and fluxes.n_limited == 0


def test_dry_donor_does_not_conduct():
    """Cell 0 dry (eta = z = 5) above wet cell 1: it may not donate."""
    problem = _chain_problem(z0=5.0)
    h = np.array([0.0, 3.0, 13.0])  # eta = [5, 3, 3]

    np.testing.assert_array_equal(_k_edge(problem, h, 10.0)[:2], 0.0)  # (0,1), (1,0)
    h_new, _ = _step(problem, h, 10.0, np.zeros(2), 1.0)
    np.testing.assert_array_equal(h_new, h)


def test_positivity_limiter_closed_form():
    """h0 = 0.1 (z0 = 4.9, eta0 = 5), dt = 1: raw outflow O = 2*10*2 = 40 m^3/s but
    only h0 A0 / dt = 10 m^3/s available, so alpha = 0.25 and 10 m^3/s moves:
    cell 0 drops 10/100 = 0.1 (to exactly dry), cell 1 rises 10/50 = 0.2."""
    problem = _chain_problem(z0=4.9)
    h = np.array([0.1, 3.0, 13.0])  # eta = [5, 3, 3] (to roundoff)
    h_new, fluxes = _step(problem, h, 10.0, np.zeros(2), 1.0)

    np.testing.assert_allclose(h_new[0], 0.0, atol=1e-15)
    np.testing.assert_allclose(h_new[1], 3.2)
    assert fluxes.n_limited == 1


def test_stable_dt_closed_form():
    """All wet, K = 10: sum_j w K = 20 on cell 0 (one edge) and 40 on cell 1 (edges
    to 0 and to Dirichlet 2), so dt = 0.5 * min(100/20, 50/40) = 0.625."""
    problem = _chain_problem()
    h = np.array([5.0, 4.0, 13.0])  # eta = [5, 4, 3], all wet
    assert stable_dt(problem, _k_edge(problem, h, 10.0), 0.5) == pytest.approx(0.625)


def test_rain_unit_conversion():
    assert mm_per_hr_to_m_per_s(3.6) == pytest.approx(1e-6)


def test_rain_ramp_closed_form():
    """t_ramp = 600: g = t/600 up to 600 s then 1; dt cap 60 s only during the ramp;
    ramp 0 is a sharp onset with no cap."""
    rain = UniformRain(3.6, ramp_s=600.0)
    rain.prepare(np.zeros(2), np.zeros(2), np.zeros(2), np.array([1.0, 3.0]))
    assert [rain.g(t) for t in (0.0, 150.0, 600.0, 1e4)] == [0.0, 0.25, 1.0, 1.0]
    np.testing.assert_allclose(rain.rate(150.0), [0.25e-6, 0.25e-6])
    assert rain.dt_cap(0.0) == 60.0 and rain.dt_cap(599.0) == 60.0
    assert rain.dt_cap(600.0) == np.inf

    sharp = UniformRain(3.6)
    assert sharp.g(0.0) == 1.0 and sharp.dt_cap(0.0) == np.inf


# --- Tier 3: contracts ---------------------------------------------------------


def test_positivity(dry_start_run):
    _, _, res = dry_start_run
    assert res.h.min() >= -1e-9


def test_frames_on_schedule(dry_start_run):
    """Simulated time really reaches each frame (res.t alone is just np.arange and
    can't show a loop that skips time). Uniform rain with a linear ramp has exact
    inflow integral Q0 (t - t_ramp/2) for t >= t_ramp, Q0 = R0 sum(A). g is
    evaluated at substep start, a left Riemann sum of an increasing ramp, so
    cum_in sits *below* that by at most Q0 * t_ramp * (dt_max / t_ramp) / 2 with
    dt_max = t_ramp / 10, i.e. Q0 t_ramp / 20."""
    problem, config, res = dry_start_run
    np.testing.assert_array_equal(res.t, np.arange(len(res.t)) * 600.0)
    assert np.nanmax(res.max_dt) <= 600.0
    # Frame 1 spans the ramp: dt capped at t_ramp / 10.
    assert res.max_dt[1] <= config.rain_ramp_s / 10.0

    Q0 = mm_per_hr_to_m_per_s(config.rain_mm_hr) * problem.A[problem.active_idx].sum()
    ramp = config.rain_ramp_s
    after = res.t >= ramp
    exact = Q0 * (res.t[after] - ramp / 2.0)
    assert np.all(res.cum_in[after] <= exact * (1 + 1e-12))
    assert np.all(res.cum_in[after] >= exact - Q0 * ramp / 20.0)


def test_run_is_deterministic(dry_start_run):
    problem, config, res = dry_start_run
    again = run(problem, config, UniformRain(config.rain_mm_hr, config.rain_ramp_s), 3600.0, 600.0)
    np.testing.assert_array_equal(again.h, res.h)
    np.testing.assert_array_equal(again.storage, res.storage)


def test_run_rejects_dry_ocean_h0(dry_start_run):
    """h0 must keep Dirichlet cells at sea_level - z; a dry ocean would silently stop
    donating (gating) while eta is still pinned."""
    problem, config, _ = dry_start_run
    h0 = initial_h(problem)
    h0[problem.dirichlet] = 0.0
    with pytest.raises(ValueError, match="Dirichlet"):
        run(problem, config, UniformRain(config.rain_mm_hr, config.rain_ramp_s), 600.0, 600.0, h0=h0)


@pytest.mark.parametrize(
    "kwargs",
    [{"K": 0.0}, {"rain_mm_hr": -1.0}, {"cfl": 0.0}, {"cfl": 1.5}, {"rain_ramp_s": -1.0}],
)
def test_hydro_config_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        HydroConfig(**kwargs)


def test_run_rejects_bad_schedule(dry_start_run):
    problem, config, _ = dry_start_run
    rain = UniformRain(config.rain_mm_hr, config.rain_ramp_s)
    with pytest.raises(ValueError):
        run(problem, config, rain, 600.0, 0.0)
    with pytest.raises(ValueError):
        run(problem, config, rain, -1.0, 600.0)


def test_problem_rejects_nan_area_on_active():
    """from_arrays enforces the finite-A contract (else stable_dt -> NaN and the run
    would silently stop advancing)."""
    p = _chain_problem()
    with pytest.raises(ValueError, match="finite"):
        Problem.from_arrays(
            p.points, p.z, np.array([100.0, np.nan, np.nan]), p.indptr, p.indices,
            p.w, p.dirichlet, p.sea_level,
        )


def test_from_tiers_rejects_mismatched_partition(mesh):
    """A partition from another terrain (same N) must not silently pair up."""
    terrain_a = build_terrain(mesh, TerrainConfig(generator="cone_pit"))
    terrain_b = build_terrain(mesh, TerrainConfig(generator="cone"))
    partition_a = build_partition(mesh, terrain_a, PartitionConfig())
    with pytest.raises(ValueError, match="partition was not built"):
        Problem.from_tiers(mesh, terrain_b, partition_a)
