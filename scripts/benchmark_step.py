#!/usr/bin/env python3
"""Per-substep cost vs N, numpy reference vs numba kernels (build step 7, DECISIONS #9).

For each mesh spacing r (R fixed): builds mesh -> terrain -> partition (cached),
spins a cone_pit run up from a dry start to a wet state with a pit lake (numba,
in memory, --spinup-hr), then on that one state times
  numpy: edge_conductance (incl. free_surface), stable_dt, advective_dt, step
  numba: kernel.edge_bounds, kernel.edge_flux (incl. the Q_in/Q_out numpy sums)
as medians over --reps calls after a warm-up, plus one whole frame
(Simulation.advance, incl. the per-frame numpy discharge diagnostic) per backend
from the same checkpoint. Prints a table; numbers feed the step-7 QA write-up.
"""
import argparse
import time

import numpy as np

from hydrosim.config import HydroConfig, MeshConfig, PartitionConfig, TerrainConfig
from hydrosim.hydro import kernel
from hydrosim.hydro.conductance import _SQRT_S_EPS, edge_conductance
from hydrosim.hydro.partition import build_partition
from hydrosim.hydro.rain import UniformRain
from hydrosim.hydro.stepper import (
    Problem,
    Simulation,
    advective_dt,
    free_surface,
    stable_dt,
    step,
)
from hydrosim.mesh.state import build_mesh
from hydrosim.terrain.state import build_terrain

FRAME_S = 600.0


def median_ms(fn, reps: int) -> float:
    """Median wall time of fn() in ms, after one warm-up call."""
    fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(times))


def bench(r: float, R: float, spinup_hr: float, reps: int) -> dict:
    """Time one mesh (spacing r, radius R) at the spun-up state; a dict of sizes and
    timings (ms per call, s per frame). Reaches into Simulation's private substep
    methods and buffers on purpose: they are exactly the units being timed."""
    mesh = build_mesh(MeshConfig(mesh_seed=0, r=r, R=R))
    terrain = build_terrain(mesh, TerrainConfig(generator="cone_pit"))
    partition = build_partition(mesh, terrain, PartitionConfig())
    problem = Problem.from_tiers(mesh, terrain, partition)
    config = HydroConfig()

    def new_sim(backend, start=None):
        rain = UniformRain(config.rain_mm_hr, config.rain_ramp_s)
        return Simulation(problem, config, rain, FRAME_S, start=start, backend=backend)

    sim = new_sim("numba")
    t0 = time.perf_counter()
    for _ in range(round(spinup_hr * 3600 / FRAME_S)):
        sim.advance()
    spinup_s = time.perf_counter() - t0
    h, t = sim.h, sim.t
    rain_rate = sim.rain.rate(t)

    eta = free_surface(problem, h)
    flow = edge_conductance(eta, h, problem.rows, problem.indices, problem.d, problem.edge_mask, config)
    dt = min(stable_dt(problem, flow.K, config.cfl), advective_dt(problem, flow.v, config.cfl))

    def conductance():
        edge_conductance(free_surface(problem, h), h, problem.rows, problem.indices,
                         problem.d, problem.edge_mask, config)

    row = {
        "r": r, "N": len(problem.z), "nnz": len(problem.rows), "edges": len(problem.edges.ei),
        "spinup_s": spinup_s, "dt": dt,
        "np_cond": median_ms(conductance, reps),
        "np_stable": median_ms(lambda: stable_dt(problem, flow.K, config.cfl), reps),
        "np_adv": median_ms(lambda: advective_dt(problem, flow.v, config.cfl), reps),
        "np_step": median_ms(lambda: step(problem, h, eta, flow.K, rain_rate, dt), reps),
        "np_sub": median_ms(lambda: sim._numpy_substep(h, t, FRAME_S), reps),
        "nb_sub": median_ms(lambda: sim._numba_substep(h, t, FRAME_S), reps),
    }
    # The two kernels separately: bounds alone, then flux on the K it left behind.
    p, c, e = problem, config, problem.edges

    def bounds():
        kernel.edge_bounds(
            h, p.z, p.dirichlet, p.sea_level, p.A, p.active_idx, p.indptr, p.w, e.ei, e.ej,
            e.d, e.entry_edge, c.manning_n, c.K_max, sim._floor_code, c.h_min, _SQRT_S_EPS,
            c.cfl, sim._K_e, sim._d_eta_e,
        )

    h_new = np.empty_like(h)

    def flux():
        kernel.edge_flux(
            h, p.A, p.active_idx, p.indptr, p.indices, p.w, e.entry_edge, e.entry_sign,
            sim._K_e, sim._d_eta_e, rain_rate, dt, sim._net, h_new,
        )

    row["nb_bounds"] = median_ms(bounds, reps)
    row["nb_flux"] = median_ms(flux, reps)

    ckpt = sim.checkpoint()
    for backend in ("numpy", "numba"):
        s = new_sim(backend, ckpt)
        t0 = time.perf_counter()
        frame = s.advance()
        row[f"{backend}_frame_s"] = time.perf_counter() - t0
        row["frame_steps"] = frame.n_steps - ckpt.steps
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-substep cost: numpy vs numba")
    parser.add_argument("--r", type=float, nargs="+", default=[600.0, 300.0, 212.0, 150.0])
    parser.add_argument("--R", type=float, default=25_000.0)
    parser.add_argument("--spinup-hr", type=float, default=6.0)
    parser.add_argument("--reps", type=int, default=50)
    args = parser.parse_args()

    rows = []
    for r in args.r:
        row = bench(r, args.R, args.spinup_hr, args.reps)
        rows.append(row)
        print(f"r={r:g}: N={row['N']}, spin-up {row['spinup_s']:.1f} s, dt {row['dt']:.3g} s", flush=True)

    print("\nper substep (ms, median):")
    print(f"{'N':>7} {'edges':>7} | {'np cond':>7} {'stable':>6} {'adv':>5} {'step':>6} {'np sub':>7}"
          f" | {'nb bnd':>6} {'flux':>5} {'nb sub':>6} | {'speedup':>7} {'ns/edge':>7}")
    for w in rows:
        print(f"{w['N']:>7} {w['edges']:>7} | {w['np_cond']:>7.2f} {w['np_stable']:>6.2f} {w['np_adv']:>5.2f}"
              f" {w['np_step']:>6.2f} {w['np_sub']:>7.2f} | {w['nb_bounds']:>6.2f} {w['nb_flux']:>5.2f}"
              f" {w['nb_sub']:>6.2f} | {w['np_sub'] / w['nb_sub']:>6.1f}x {1e6 * w['nb_sub'] / w['edges']:>7.1f}")
    print("\none frame (600 s simulated) from the same state, incl. per-frame diagnostics:")
    for w in rows:
        print(f"  N={w['N']:>7}: {w['frame_steps']} substeps, numpy {w['numpy_frame_s']:.3f} s,"
              f" numba {w['numba_frame_s']:.3f} s ({w['numpy_frame_s'] / w['numba_frame_s']:.1f}x)")


if __name__ == "__main__":
    main()
