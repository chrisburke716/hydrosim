#!/usr/bin/env python3
"""K_max sweep (build step 7, DECISIONS #2/#9): does the lake/outflow solution
converge as the conductance cap grows, and what does each cap cost?

For each --K-max value, opens (or resumes) the recorded run of --generator (default
cone_lake, which fills, spills at ~17 h and then carries throughflow) and extends it
to --t-end-hr. Wall time covers only the frames this invocation advanced; resumed
frames are reported as cached. Per run it reports substeps, the stiffness bound,
ms per substep (wall time / substeps, so it includes the per-frame recorder write and
discharge diagnostic -- most visible at low K_max, where frames have few substeps), t_99.9 (the first frame with Q_out >= 99.9% of Q_in: the lake has
spilled and its throughflow settled; the spill itself is earlier), and at the
last frame the lake level and tilt (max - min eta over the closed basin from a
priority flood of z) and Q_out / Q_in. --plot overlays the hydrographs, lake level,
tilt and diffusive bound against time.
"""
import argparse
import heapq
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hydrosim.config import HydroConfig, MeshConfig, PartitionConfig, RecordConfig, TerrainConfig
from hydrosim.hydro.partition import build_partition
from hydrosim.hydro.rain import UniformRain
from hydrosim.mesh.state import build_mesh
from hydrosim.record import Recording, open_run
from hydrosim.terrain.state import build_terrain


def closed_basins(z: np.ndarray, indptr, indices, dirichlet: np.ndarray) -> np.ndarray:
    """Vertices below their spill level: a priority flood of z inward from the
    Dirichlet set, true where the filled surface lies above z. (A diagnostic
    stand-in; the real priority-flood pipeline is build step 9.)"""
    fill = np.full(len(z), np.inf)
    done = np.zeros(len(z), dtype=bool)
    heap = [(z[i], i) for i in np.flatnonzero(dirichlet)]
    fill[dirichlet] = z[dirichlet]
    heapq.heapify(heap)
    while heap:
        level, i = heapq.heappop(heap)
        if done[i]:
            continue
        done[i] = True
        for j in indices[indptr[i]:indptr[i + 1]]:
            if not done[j] and max(level, z[j]) < fill[j]:
                fill[j] = max(level, z[j])
                heapq.heappush(heap, (fill[j], j))
    return fill > z


def lake_series(rec: Recording, basin_active: np.ndarray, A: np.ndarray):
    """(A-weighted mean eta, max - min eta) over the basin cells, per frame."""
    z = rec.z[rec.active_idx][basin_active]
    a = A[basin_active]
    eta = z + np.asarray(rec.h[:, basin_active], dtype=float)
    return (eta * a).sum(axis=1) / a.sum(), np.ptp(eta, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="K_max convergence and cost sweep")
    parser.add_argument("--generator", default="cone_lake")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--r", type=float, default=300.0)
    parser.add_argument("--R", type=float, default=25_000.0)
    parser.add_argument("--K-max", type=float, nargs="+", default=[750, 1500, 5000, 15000, 50000])
    parser.add_argument("--t-end-hr", type=float, default=48.0)
    parser.add_argument("--rain-mm-hr", type=float, default=HydroConfig.rain_mm_hr)
    parser.add_argument("--frame-min", type=float, default=10.0)
    parser.add_argument("--runs-root", default=RecordConfig.root)
    parser.add_argument("--plot", default=None, help="PNG path for the overlay plot")
    args = parser.parse_args()

    mesh = build_mesh(MeshConfig(mesh_seed=args.seed, r=args.r, R=args.R))
    terrain = build_terrain(mesh, TerrainConfig(generator=args.generator))
    partition = build_partition(mesh, terrain, PartitionConfig())
    indptr, indices = mesh.csr_pattern
    basin = closed_basins(terrain.z, indptr, indices, partition.dirichlet)
    act = partition.active_idx
    basin_active = basin[act]
    print(f"N={len(terrain.z)}  closed-basin cells={basin_active.sum()}")
    record = RecordConfig(frame_interval_s=args.frame_min * 60.0, root=args.runs_root)
    n_frames = int(np.ceil(args.t_end_hr * 3600.0 / record.frame_interval_s - 1e-9)) + 1

    results = []
    for K_max in args.K_max:
        hydro = HydroConfig(K_max=float(K_max), rain_mm_hr=args.rain_mm_hr)
        rain = UniformRain(hydro.rain_mm_hr, hydro.rain_ramp_s)
        sim, recorder = open_run(mesh, terrain, partition, hydro, rain, record)
        k0, steps0, t0 = sim.k, sim.steps, time.perf_counter()
        with recorder:
            while sim.k < n_frames - 1:
                recorder.append(sim.advance(), sim.checkpoint())
        wall, new_steps = time.perf_counter() - t0, sim.steps - steps0
        rec = Recording(recorder.run_dir)
        s = {name: col[:n_frames] for name, col in rec.scalars.items()}
        t = s["t"]
        q_in = np.diff(s["cum_in"]) / np.diff(t)
        q_out = np.diff(s["cum_out"]) / np.diff(t)
        eta, tilt = (a[:n_frames] for a in lake_series(rec, basin_active, mesh.A[act]))
        spilled = np.flatnonzero(q_out >= 0.999 * q_in)
        results.append({
            "K_max": K_max, "t": t, "q_out": q_out, "eta": eta, "tilt": tilt,
            "bound": s["dt_bound_min"], "steps": int(s["n_steps"][-1]),
            "cached_frames": k0, "wall": wall, "new_steps": new_steps,
            "t_999": t[spilled[0] + 1] / 3600 if len(spilled) else np.nan,
            "out_in": q_out[-1] / q_in[-1],
        })
        r = results[-1]
        timing = (f"{wall:.1f} s, {1e3 * wall / new_steps:.3f} ms/step" if new_steps
                  else "cached")
        print(f"K_max={K_max:>7g}: {r['steps']} substeps (frames 0-{k0} cached), {timing}", flush=True)

    hdr = (f"{'K_max':>7} {'substeps':>9} {'/day':>8} {'min bound s':>11} {'ms/step':>7} "
           f"{'t_99.9 h':>8} {'lake eta m':>11} {'tilt m':>8} {'Qout/Qin':>9}")
    print("\n" + hdr)
    days = args.t_end_hr / 24.0
    for r in results:
        ms = f"{1e3 * r['wall'] / r['new_steps']:.3f}" if r["new_steps"] else "cached"
        print(f"{r['K_max']:>7g} {r['steps']:>9} {r['steps'] / days:>8.0f} "
              f"{np.nanmin(r['bound']):>11.3g} {ms:>7} {r['t_999']:>8.2f} "
              f"{r['eta'][-1]:>11.4f} {r['tilt'][-1]:>8.4f} {r['out_in']:>9.6f}")

    if args.plot:
        fig, axes = plt.subplots(4, 1, figsize=(7, 10), sharex=True)
        for r in results:
            th = r["t"] / 3600.0
            label = f"K_max {r['K_max']:g}"
            axes[0].plot(th[1:], r["q_out"], label=label)
            axes[1].plot(th, r["eta"], label=label)
            axes[2].semilogy(th, np.maximum(r["tilt"], 1e-6), label=label)
            axes[3].semilogy(th[1:], r["bound"][1:], label=label)
        axes[0].set_ylabel("Q_out (m³/s)")
        axes[1].set_ylabel("lake η, area mean (m)")
        axes[2].set_ylabel("lake tilt max−min η (m)")
        axes[3].set_ylabel("min diffusive bound (s)")
        axes[3].set_xlabel("t (h)")
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=110)
        print(f"Saved {args.plot}")


if __name__ == "__main__":
    main()
