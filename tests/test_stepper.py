import os
from pathlib import Path

import numpy as np
import pytest

from hydrosim.config import HydroConfig, PartitionConfig, TerrainConfig
from hydrosim.hydro.conductance import edge_conductance
from hydrosim.hydro.partition import build_partition
from hydrosim.hydro.rain import UniformRain, mm_per_hr_to_m_per_s
from hydrosim.hydro.stepper import (
    Problem,
    Simulation,
    advective_dt,
    discharge,
    free_surface,
    initial_h,
    run,
    stable_dt,
    step,
)
from hydrosim.terrain.state import build_terrain


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Terrain cache is CWD-relative; keep test writes out of the repo's cache/."""
    monkeypatch.chdir(tmp_path)


def _cone_pit_problem(mesh) -> Problem:
    terrain = build_terrain(mesh, TerrainConfig(generator="cone_pit"))
    partition = build_partition(mesh, terrain, PartitionConfig(sea_level=0.0))
    return Problem.from_tiers(mesh, terrain, partition)


def _k_edge(problem: Problem, h: np.ndarray, config: HydroConfig) -> np.ndarray:
    """Manning K per CSR entry at depth h."""
    flow = edge_conductance(
        free_surface(problem, h), h, problem.rows, problem.indices, problem.d,
        problem.edge_mask, config,
    )
    return flow.K


def _step(problem, h, K_edge, rain, dt):
    """One substep from depth h with the given per-entry K (the run() inner loop,
    unrolled)."""
    eta = free_surface(problem, h)
    return step(problem, h, eta, K_edge, rain, dt)


def _transpose(problem: Problem) -> np.ndarray:
    """Permutation t with entry t[e] = (indices[e], rows[e]), the reverse of e."""
    n = len(problem.z)
    key = problem.rows.astype(np.int64) * n + problem.indices
    rev = problem.indices.astype(np.int64) * n + problem.rows
    order = np.argsort(key)
    return order[np.searchsorted(key[order], rev)]


@pytest.fixture(scope="module")
def dry_start_run(mesh, tmp_path_factory):
    """cone_pit, dry start, 50 mm/hr (default 600 s onset ramp) for 1 hour in
    10-minute frames, default Manning K. No lake forms on this mesh within the hour,
    so K stays below K_max and the advective bound (~36 s) sets dt after the ramp
    (the cap is exercised by the lake-at-rest and K-symmetry tests). cfl = 1, the
    largest valid value: at the bare per-edge d/v a multi-outlet cell can export
    more than it holds, so the positivity limiter engages and the mass check
    covers limited steps (at the default cfl = 0.5 it doesn't, by design). The ramp's
    t_ramp/10 = 60 s cap bounds the first, all-dry substeps (whose bounds are
    infinite). Runoff reaches the coast well within the hour. Built in its own temp CWD for
    the same reason as conftest's meshes (module fixtures run before the autouse
    chdir)."""
    previous = os.getcwd()
    os.chdir(tmp_path_factory.mktemp("terrain_cache"))
    try:
        problem = _cone_pit_problem(mesh)
    finally:
        os.chdir(previous)
    config = HydroConfig(rain_mm_hr=50.0, cfl=1.0)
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
    config = HydroConfig()

    for _ in range(100):
        K_edge = _k_edge(problem, h, config)
        assert K_edge.max() == config.K_max  # flat lake, S = 0: K saturates the cap
        dt = stable_dt(problem, K_edge, 0.5)
        h_new, fluxes = _step(problem, h, K_edge, zero_rain, dt)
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
    K_edge = _k_edge(problem, h, HydroConfig())
    dt = stable_dt(problem, K_edge, 0.5)

    h_new, _ = _step(problem, h, K_edge, np.zeros(act.size), dt)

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
# Vertices 0 - 1 - 2 at x = 0, 10, 20 m, w = 2 on both edges, A = [100, 50, -] m^2.
# Vertex 2 is Dirichlet with sea_level = 3 and bed -10, so with eta_1 = 3 the 1-2
# edge is flat. The stepper tests here feed step() a constant K = 10 on every edge
# (Manning K's own closed forms are in test_conductance.py).


def _chain_problem(z0: float = 0.0) -> Problem:
    indptr = np.array([0, 1, 3, 4])
    indices = np.array([1, 0, 2, 1])
    return Problem.from_arrays(
        points=np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]]),
        z=np.array([z0, 0.0, -10.0]),
        A=np.array([100.0, 50.0, np.nan]),
        indptr=indptr,
        indices=indices,
        w=np.full(4, 2.0),
        dirichlet=np.array([False, False, True]),
        sea_level=3.0,
    )


K_CHAIN = np.full(4, 10.0)


def test_flux_direction_and_magnitude():
    """eta = [5, 3], both wet: d eta/dt = w K (eta_j - eta_i) / A_i
    = 2*10*(3-5)/100 = -0.4 on cell 0 and 2*10*(5-3)/50 = +0.8 on cell 1.
    (A sign error would still conserve mass and be well-balanced.)"""
    problem = _chain_problem()
    h = np.array([5.0, 3.0, 13.0])  # eta = [5, 3, 3]
    dt = 1e-3  # small enough that the limiter does not engage
    h_new, fluxes = _step(problem, h, K_CHAIN, np.zeros(2), dt)

    np.testing.assert_allclose((h_new[:2] - h[:2]) / dt, [-0.4, 0.8])
    assert h_new[2] == 13.0
    assert fluxes.Q_out == 0.0 and fluxes.n_limited == 0


def test_positivity_limiter_closed_form():
    """h0 = 0.1 (z0 = 4.9, eta0 = 5), dt = 1: raw outflow O = 2*10*2 = 40 m^3/s but
    only h0 A0 / dt = 10 m^3/s available, so alpha = 0.25 and 10 m^3/s moves:
    cell 0 drops 10/100 = 0.1 (to exactly dry), cell 1 rises 10/50 = 0.2."""
    problem = _chain_problem(z0=4.9)
    h = np.array([0.1, 3.0, 13.0])  # eta = [5, 3, 3] (to roundoff)
    h_new, fluxes = _step(problem, h, K_CHAIN, np.zeros(2), 1.0)

    np.testing.assert_allclose(h_new[0], 0.0, atol=1e-15)
    np.testing.assert_allclose(h_new[1], 3.2)
    assert fluxes.n_limited == 1


def test_stable_dt_closed_form():
    """All wet, K = 10: sum_j w K = 20 on cell 0 (one edge) and 40 on cell 1 (edges
    to 0 and to Dirichlet 2), so dt = 0.5 * min(100/20, 50/40) = 0.625."""
    problem = _chain_problem()
    h = np.array([5.0, 4.0, 13.0])  # eta = [5, 4, 3], all wet
    assert stable_dt(problem, K_CHAIN, 0.5) == pytest.approx(0.625)


def test_advective_dt_closed_form():
    """d = 10 m on every chain edge: v = [2.857..., 0, 1, 0] -> min d / v = 3.5 s
    (from the faster edge), times cfl = 0.5 -> 1.75 s; nothing flowing -> inf."""
    problem = _chain_problem()
    v = np.array([1.0 / 0.35, 0.0, 1.0, 0.0])
    assert advective_dt(problem, v, 0.5) == pytest.approx(1.75)
    assert advective_dt(problem, np.zeros(4), 0.5) == np.inf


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


def test_run_honours_advective_bound(dry_start_run):
    """After the ramp the diffusive bound here is ~9,400 s, far above the 600 s frame,
    so only the advective bound (~36 s) keeps substeps short; without it run()
    would take whole-frame steps."""
    _, config, res = dry_start_run
    after = res.t > config.rain_ramp_s
    assert np.all(res.dt_bound_min[after] > 600.0)
    assert np.all(res.adv_bound_min[after] < 100.0)
    assert np.all(res.max_dt[after] < 100.0)


def test_run_is_deterministic(dry_start_run):
    problem, config, res = dry_start_run
    again = run(problem, config, UniformRain(config.rain_mm_hr, config.rain_ramp_s), 3600.0, 600.0)
    np.testing.assert_array_equal(again.h, res.h)
    np.testing.assert_array_equal(again.storage, res.storage)


def test_simulation_resume_is_bit_identical(dry_start_run):
    """3 frames, checkpoint, a fresh Simulation from it, 3 more == 6 straight
    (the recorder's resume contract), and run() == collected advance() frames."""
    problem, config, res = dry_start_run

    def rain():
        return UniformRain(config.rain_mm_hr, config.rain_ramp_s)

    first = Simulation(problem, config, rain(), 600.0)
    head = [first.initial_frame()] + [first.advance() for _ in range(3)]
    resumed = Simulation(problem, config, rain(), 600.0, start=first.checkpoint())
    frames = head + [resumed.advance() for _ in range(3)]
    for k, frame in enumerate(frames):
        assert frame.k == k and frame.t == res.t[k]
        np.testing.assert_array_equal(frame.h[problem.active_idx].astype(np.float32), res.h[k])
        assert frame.storage == res.storage[k] and frame.cum_out == res.cum_out[k]
        assert frame.n_steps == res.n_steps[k]
        np.testing.assert_array_equal(frame.dq_rel, res.dq_rel[k])


def test_discharge_closed_form():
    """eta = [1.1, 1.0, 3] on the chain (default Manning). Edge 0-1: donor 0, h = 1,
    S = 0.01 -> K = 1 / 0.0035 (as test_conductance), q into row 0 = w K (1.0 - 1.1)
    = -57.142857..., antisymmetric. Edge 1-2: the ocean (h = 13) donates down
    S = 0.2, K = 13^(5/3) / (0.035 sqrt 0.2) ~ 4592 (just under K_max), so
    q into 1 = 2 * K * 2 ~ 1.84e4 and into 2 the negative (the entry is active: one
    endpoint is non-Dirichlet)."""
    problem = _chain_problem(z0=0.1)
    q = discharge(problem, np.array([1.0, 1.0, 13.0]), HydroConfig())
    q_sea = 4.0 * 13.0 ** (5 / 3) / (0.035 * np.sqrt(0.2))
    np.testing.assert_allclose(q, [-0.2 / 0.0035, 0.2 / 0.0035, q_sea, -q_sea], rtol=1e-9)


def test_frame_steady_state_scalars(dry_start_run):
    """max_dhdt and dq_rel recomputed independently from consecutive float64 frame
    states."""
    problem, config, _ = dry_start_run
    sim = Simulation(problem, config, UniformRain(config.rain_mm_hr, config.rain_ramp_s), 600.0)
    frames = [sim.initial_frame()] + [sim.advance() for _ in range(3)]
    assert np.isnan(frames[0].max_dhdt) and np.isnan(frames[0].dq_rel)
    act = problem.active_idx
    for prev, cur in zip(frames, frames[1:]):
        q0, q1 = discharge(problem, prev.h, config), discharge(problem, cur.h, config)
        assert cur.dq_rel == pytest.approx(np.linalg.norm(q1 - q0) / np.linalg.norm(q1), rel=1e-12)
        assert cur.max_dhdt == pytest.approx(np.abs(cur.h[act] - prev.h[act]).max() / 600.0, rel=1e-12)
    assert np.isnan([f.dq_rel_window for f in frames]).all()  # window not yet full


def test_dq_rel_window_spans_the_window(dry_start_run):
    """frame_interval 600 s -> w = 6 frames: dq_rel_window is NaN through frame 5,
    then compares frame k with frame k - 6 (checked at k = 6 and 7, the latter
    exercising the rolling history)."""
    problem, config, _ = dry_start_run
    sim = Simulation(problem, config, UniformRain(config.rain_mm_hr, config.rain_ramp_s), 600.0)
    assert sim.dq_window == 6
    frames = [sim.initial_frame()] + [sim.advance() for _ in range(7)]
    assert np.isnan([f.dq_rel_window for f in frames[:6]]).all()
    for k in (6, 7):
        q0, q1 = discharge(problem, frames[k - 6].h, config), discharge(problem, frames[k].h, config)
        assert frames[k].dq_rel_window == pytest.approx(
            np.linalg.norm(q1 - q0) / np.linalg.norm(q1), rel=1e-12
        )


def test_simulation_rejects_h0_and_checkpoint(dry_start_run):
    problem, config, _ = dry_start_run
    sim = Simulation(problem, config, UniformRain(1.0), 600.0)
    with pytest.raises(ValueError, match="not both"):
        Simulation(problem, config, UniformRain(1.0), 600.0, h0=sim.h, start=sim.checkpoint())


def test_checkpoint_with_roundoff_negative_h_resumes(dry_start_run):
    """The limiter keeps h >= 0 only to roundoff, so a checkpoint may carry ~-1e-19;
    it must still resume (a user-supplied h0 like that is rejected)."""
    problem, config, _ = dry_start_run
    sim = Simulation(problem, config, UniformRain(1.0), 600.0)
    cp = sim.checkpoint()
    cp.h[problem.active_idx[0]] = -1e-19
    Simulation(problem, config, UniformRain(1.0), 600.0, start=cp).advance()
    with pytest.raises(ValueError, match=">= 0"):
        Simulation(problem, config, UniformRain(1.0), 600.0, h0=cp.h)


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
    [
        {"manning_n": 0.0},
        {"manning_n": np.nan},
        {"manning_n": np.inf},
        {"K_max": 0.0},
        {"K_max": np.nan},
        {"K_max": np.inf},
        {"floor_mode": "soft"},
        {"h_min": 0.0},
        {"h_min": np.inf},
        {"rain_mm_hr": -1.0},
        {"cfl": 0.0},
        {"cfl": 1.5},
        {"rain_ramp_s": -1.0},
    ],
)
def test_hydro_config_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        HydroConfig(**kwargs)


def test_hydro_config_h_min_unused_without_floor():
    HydroConfig(floor_mode="none", h_min=0.0)


def test_manning_k_symmetric_mid_run(dry_start_run):
    """K_ij == K_ji bit-exactly on every entry -- what makes the flux antisymmetric
    and stable_dt see one stiffness per edge. State: the run's last frame (all wet
    by then), with every third active cell dried, the pit flooded flat to eta = 0
    (wet-wet ties) and one wet/dry tie (eta_i == z_j, h_j = 0), where the
    direction-dependent tie rule of build step 4 gave K_ij != K_ji."""
    problem, config, res = dry_start_run
    act = problem.active_idx
    h = initial_h(problem)
    h[act] = res.h[-1]
    h[act[::3]] = 0.0
    pit = ~problem.dirichlet & (problem.z < 0.0)
    h[pit] = -problem.z[pit]
    # A wet/dry tie on some active edge i -> j uphill.
    z, rows, cols = problem.z, problem.rows, problem.indices
    for e in np.flatnonzero(~problem.dirichlet[rows] & ~problem.dirichlet[cols] & ~pit[rows]):
        i, j = rows[e], cols[e]
        if z[j] > z[i] and z[i] + (z[j] - z[i]) == z[j]:
            h[i], h[j] = z[j] - z[i], 0.0
            break
    else:
        pytest.fail("no exactly representable wet/dry tie found")
    K = _k_edge(problem, h, config)
    assert K[e] > 0.0
    assert K.max() == config.K_max and np.any((K > 0) & (K < config.K_max))
    np.testing.assert_array_equal(K, K[_transpose(problem)])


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


def test_problem_edge_lengths_euclidean():
    """A 3-4-5 diagonal (axis-aligned chains can't tell L2 from L1)."""
    p = Problem.from_arrays(
        np.array([[0.0, 0.0], [3.0, 4.0]]), np.zeros(2), np.array([1.0, 1.0]),
        np.array([0, 1, 2]), np.array([1, 0]), np.ones(2), np.zeros(2, dtype=bool), 0.0,
    )
    np.testing.assert_array_equal(p.d, [5.0, 5.0])


def test_problem_rejects_zero_length_active_edge():
    p = _chain_problem()
    for points in (np.zeros((3, 2)), np.array([[0.0, 0.0], [np.nan, 0.0], [20.0, 0.0]])):
        with pytest.raises(ValueError, match="length"):
            Problem.from_arrays(
                points, p.z, p.A, p.indptr, p.indices, p.w, p.dirichlet, p.sea_level
            )


def test_from_tiers_rejects_mismatched_partition(mesh):
    """A partition from another terrain (same N) must not silently pair up."""
    terrain_a = build_terrain(mesh, TerrainConfig(generator="cone_pit"))
    terrain_b = build_terrain(mesh, TerrainConfig(generator="cone"))
    partition_a = build_partition(mesh, terrain_a, PartitionConfig())
    with pytest.raises(ValueError, match="partition was not built"):
        Problem.from_tiers(mesh, terrain_b, partition_a)


def test_prefill_fills_closed_basins_to_spill(fine_mesh):
    """cone_lake's basin (the only closed depression) starts at one flat level --
    its spill level, the lowest rim vertex's z -- with h > 0 exactly there and
    0 on the rest of the land; the dry start is unchanged."""
    terrain = build_terrain(fine_mesh, TerrainConfig(generator="cone_lake"))
    partition = build_partition(fine_mesh, terrain, PartitionConfig(sea_level=0.0))
    problem = Problem.from_tiers(fine_mesh, terrain, partition)
    dry, full = initial_h(problem), initial_h(problem, prefill=True)
    lake = full > dry
    assert lake.sum() >= 10 and not np.any(lake & partition.dirichlet)
    eta = terrain.z[lake] + full[lake]
    np.testing.assert_allclose(eta, eta[0], rtol=0, atol=1e-9)
    indptr, indices = fine_mesh.csr_pattern
    rim = np.unique(np.concatenate([indices[indptr[i]:indptr[i + 1]] for i in np.flatnonzero(lake)]))
    rim = rim[~lake[rim]]
    np.testing.assert_allclose(eta[0], terrain.z[rim].min(), rtol=0, atol=1e-9)
    np.testing.assert_array_equal(full[~lake], dry[~lake])


def test_prefill_rejects_unreachable_vertices():
    """Vertices 0-1 are linked to each other but not to the Dirichlet vertex 2, so
    they have no spill level (fill = inf)."""
    problem = Problem.from_arrays(
        points=np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]]),
        z=np.array([1.0, 0.0, -10.0]),
        A=np.array([100.0, 50.0, np.nan]),
        indptr=np.array([0, 1, 2, 2]),
        indices=np.array([1, 0]),
        w=np.full(2, 2.0),
        dirichlet=np.array([False, False, True]),
        sea_level=0.0,
    )
    with pytest.raises(ValueError, match="no path"):
        initial_h(problem, prefill=True)
