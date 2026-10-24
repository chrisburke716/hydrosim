#!/usr/bin/env python3
"""K_max sweep (build step 7, DECISIONS #2/#9): does the lake/outflow solution
converge as the conductance cap grows, and what does each cap cost?

For each --K-max value, opens (or resumes) the recorded run of the terrain given by
the TerrainConfig flags (--generator default cone_lake, which fills, spills at ~17 h
and then carries throughflow; --generator ridged for real terrain) and extends it
to --t-end-hr. Wall time covers only the frames this invocation advanced; resumed
frames are reported as cached. Per run it reports substeps, the stiffness bound,
ms per substep (wall time / substeps, so it includes the per-frame recorder write and
discharge diagnostic -- most visible at low K_max, where frames have few substeps), t_99.9 (the first frame with Q_out >= 99.9% of Q_in: the lake has
spilled and its throughflow settled; the spill itself is earlier), Q_out / Q_in,
and at the last frame, for each of the --n-lakes largest closed basins (a priority
flood of z, diagnostics.depressions), the lake level and tilt (max - min eta over its
cells with h > LAKE_H). --plot overlays the hydrographs, lake level, tilts and
diffusive bound against time.
"""
import argparse
import dataclasses
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hydrosim.config import HydroConfig, MeshConfig, PartitionConfig, RecordConfig, TerrainConfig
from hydrosim.diagnostics.depressions import basin_labels, spill_surface
from hydrosim.hydro.partition import build_partition
from hydrosim.hydro.rain import UniformRain
from hydrosim.mesh.state import build_mesh
from hydrosim.record import Recording, open_run
from hydrosim.terrain.state import build_terrain


# A basin cell counts as lake surface at a frame when h exceeds this (m), so a
# still-filling basin's tilt is measured over its water, not its dry flanks.
LAKE_H = 0.1


def lake_series(rec: Recording, cells: np.ndarray, A: np.ndarray):
    """(A-weighted mean eta, max - min eta) over one basin's wet cells (h > LAKE_H)
    per frame; NaN while fewer than 2 are wet. `cells`: active indices."""
    z = rec.z[rec.active_idx][cells]
    h = np.asarray(rec.h[:, cells], dtype=float)
    eta = np.where(h > LAKE_H, z + h, np.nan)
    a = np.where(h > LAKE_H, A[cells], 0.0)
    n_wet = (h > LAKE_H).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nansum(eta * a, axis=1) / a.sum(axis=1)
        tilt = np.nanmax(eta, axis=1, initial=-np.inf) - np.nanmin(eta, axis=1, initial=np.inf)
    return np.where(n_wet >= 2, mean, np.nan), np.where(n_wet >= 2, tilt, np.nan)


def main() -> None:
    parser = argparse.ArgumentParser(description="K_max convergence and cost sweep")
    # One flag per TerrainConfig field, as in hydro_run.py (so runs are shared with
    # it), but defaulting to cone_lake.
    for field in dataclasses.fields(TerrainConfig):
        default = "cone_lake" if field.name == "generator" else field.default
        parser.add_argument("--" + field.name.replace("_", "-"), type=type(field.default), default=default)
    parser.add_argument("--seed", type=int, default=0, help="mesh seed")
    parser.add_argument("--r", type=float, default=300.0)
    parser.add_argument("--R", type=float, default=25_000.0)
    parser.add_argument("--K-max", type=float, nargs="+", default=[750, 1500, 5000, 15000, 50000])
    parser.add_argument("--t-end-hr", type=float, default=48.0)
    parser.add_argument("--rain-mm-hr", type=float, default=HydroConfig.rain_mm_hr)
    parser.add_argument("--frame-min", type=float, default=10.0)
    parser.add_argument("--runs-root", default=RecordConfig.root)
    parser.add_argument("--plot", default=None, help="PNG path for the overlay plot")
    parser.add_argument("--n-lakes", type=int, default=3, help="largest closed basins to report")
    parser.add_argument("--prefill", action=argparse.BooleanOptionalAction, default=False,
                        help="start with closed basins full (HydroConfig.prefill)")
    args = parser.parse_args()

    mesh = build_mesh(MeshConfig(mesh_seed=args.seed, r=args.r, R=args.R))
    terrain = build_terrain(mesh, TerrainConfig(
        **{f.name: getattr(args, f.name) for f in dataclasses.fields(TerrainConfig)}
    ))
    partition = build_partition(mesh, terrain, PartitionConfig())
    indptr, indices = mesh.csr_pattern
    fill = spill_surface(terrain.z, indptr, indices, partition.dirichlet, partition.config.sea_level)
    act = partition.active_idx
    labels = basin_labels(fill, terrain.z, indptr, indices)[act]
    sizes = np.bincount(labels[labels >= 0])
    # The --n-lakes basins with the most cells, fixed from the terrain so every K_max
    # reports the same lakes; as active-index arrays.
    lakes = [np.flatnonzero(labels == b) for b in np.argsort(-sizes, kind="stable")[: args.n_lakes]]
    print(f"N={len(terrain.z)}  closed basins={len(sizes)}  cells={int(sizes.sum())}  "
          f"reported lakes: {[len(c) for c in lakes]} cells")
    record = RecordConfig(frame_interval_s=args.frame_min * 60.0, root=args.runs_root)
    n_frames = int(np.ceil(args.t_end_hr * 3600.0 / record.frame_interval_s - 1e-9)) + 1

    results = []
    for K_max in args.K_max:
        hydro = HydroConfig(K_max=float(K_max), rain_mm_hr=args.rain_mm_hr, prefill=args.prefill)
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
        series = [lake_series(rec, c, mesh.A[act]) for c in lakes]
        eta = [e[:n_frames] for e, _ in series]
        tilt = [tl[:n_frames] for _, tl in series]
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
           f"{'t_99.9 h':>8} {'Qout/Qin':>9}"
           + "".join(f" {f'L{i} eta m':>10} {f'L{i} tilt':>8}" for i in range(len(lakes))))
    print("\n" + hdr)
    days = args.t_end_hr / 24.0
    for r in results:
        ms = f"{1e3 * r['wall'] / r['new_steps']:.3f}" if r["new_steps"] else "cached"
        print(f"{r['K_max']:>7g} {r['steps']:>9} {r['steps'] / days:>8.0f} "
              f"{np.nanmin(r['bound']):>11.3g} {ms:>7} {r['t_999']:>8.2f} {r['out_in']:>9.6f}"
              + "".join(f" {e[-1]:>10.4f} {tl[-1]:>8.4f}" for e, tl in zip(r["eta"], r["tilt"])))

    if args.plot:
        fig, axes = plt.subplots(4, 1, figsize=(7, 10), sharex=True)
        for r in results:
            th = r["t"] / 3600.0
            label = f"K_max {r['K_max']:g}"
            axes[0].plot(th[1:], r["q_out"], label=label)
            line, = axes[1].plot(th, r["eta"][0], label=label) if lakes else (None,)
            for i, tl in enumerate(r["tilt"]):
                axes[2].semilogy(th, np.maximum(tl, 1e-6), linestyle=["-", "--", ":"][i % 3],
                                 color=line.get_color(), label=label if i == 0 else None)
            axes[3].semilogy(th[1:], r["bound"][1:], label=label)
        axes[0].set_ylabel("Q_out (m³/s)")
        axes[1].set_ylabel("lake L0 η, area mean (m)")
        axes[2].set_ylabel("tilt max−min η (m)\nL0 solid, L1 dashed, L2 dotted")
        axes[3].set_ylabel("min diffusive bound (s)")
        axes[3].set_xlabel("t (h)")
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=110)
        print(f"Saved {args.plot}")


if __name__ == "__main__":
    main()
