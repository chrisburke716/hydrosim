#!/usr/bin/env python3
"""Tier D QA run (build steps 4-5): rain on a dry island, Manning-K diffusive wave.

Builds mesh -> terrain -> partition (cached Tier A/B path), runs the stepper from a
dry start, and prints run statistics (wall time, substeps, dt range, per-step cost,
diffusive and advective bounds, final mass-balance error). Records to
runs/<run_key>/ by default (hydrosim.record): an existing run with the same
parameters is resumed and extended to --t-end-hr rather than recomputed (stats then
cover the whole run; wall time and per-step cost only this invocation's substeps).
--no-record runs in memory instead. Optionally writes:

- --snapshots DIR: top-view PNGs of water depth at ~4 frames (log colour scale;
  dry cells tan, ocean navy).
- --timeseries PATH: Q_in / Q_out, storage, relative mass error and dt vs time.

For interactive viewing use scripts/view_run.py. Imports pyvista directly, as an
accepted exception to the triangulate.py/viz/-only rule (see triangulate.py's
to_pyvista docstring) — a diagnostic script, not simulation code.
"""
import argparse
import dataclasses
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

from hydrosim.config import (
    HydroConfig,
    MeshConfig,
    PartitionConfig,
    RecordConfig,
    TerrainConfig,
)
from hydrosim.hydro.partition import build_partition
from hydrosim.hydro.rain import UniformRain
from hydrosim.hydro.stepper import Problem, RunResult, run
from hydrosim.mesh.state import MeshState, build_mesh
from hydrosim.mesh.triangulate import to_pyvista
from hydrosim.record import Recording, open_run
from hydrosim.terrain.state import build_terrain

CONFIG_CLASSES = (TerrainConfig, PartitionConfig, HydroConfig)
# Log10 depth colour range (m): 1e-7 m .. 10 m. Shallower (incl. exactly dry) is
# drawn tan; thin films on steep upper slopes (~1e-6 m under step 4's constant K)
# would be misleadingly painted dry by a 0.1 mm floor.
LOG_DEPTH_CLIM = (-7.0, 1.0)


def mass_error(res: RunResult) -> np.ndarray:
    """|storage change - (in - out)| / scale per frame, scale = max(in, initial
    storage) so a no-rain run (e.g. draining a wet start) still reports errors;
    NaN where both are 0."""
    balance = (res.storage - res.storage[0]) - (res.cum_in - res.cum_out)
    scale = np.maximum(res.cum_in, res.storage[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(scale > 0, np.abs(balance) / scale, np.nan)


def save_snapshots(mesh: MeshState, res: RunResult, out_dir: Path) -> None:
    """Top-view log-depth renders at ~4 evenly spaced frames after t = 0."""
    out_dir.mkdir(parents=True, exist_ok=True)
    surface = to_pyvista(mesh.points, mesh.delaunay)
    if len(res.t) < 2:
        print("Only one frame (t = 0); no snapshots written.")
        return
    frames = np.unique(np.linspace(1, len(res.t) - 1, 4).round().astype(int))
    for k in frames:
        log_h = np.full(len(mesh.points), np.nan)  # NaN = ocean (Dirichlet)
        depth = res.h[k].astype(float)
        log_h[res.active_idx] = np.where(depth > 0, np.log10(np.maximum(depth, 1e-30)), -30)
        surface["log10_h"] = log_h
        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(
            surface,
            scalars="log10_h",
            cmap="Blues",
            clim=LOG_DEPTH_CLIM,
            below_color="tan",
            nan_color="navy",
            interpolate_before_map=True,
            scalar_bar_args={"title": "log10 depth (m)"},
        )
        plotter.add_text(f"t = {res.t[k] / 3600:.2f} h", font_size=12)
        plotter.view_xy()
        plotter.enable_parallel_projection()
        path = out_dir / f"depth_t{res.t[k] / 3600:07.2f}h.png"
        plotter.screenshot(str(path))
        plotter.close()
        print(f"Saved {path}")


def save_timeseries(res: RunResult, path: str) -> None:
    """Q_in/Q_out (frame-averaged), storage, mass error, dt, and the steady-state
    candidates max |dh/dt| and dq_rel vs time."""
    t_hr = res.t / 3600.0
    dt_frame = np.diff(res.t)
    fig, axes = plt.subplots(5, 1, figsize=(7, 11), sharex=True)
    axes[0].plot(t_hr[1:], np.diff(res.cum_in) / dt_frame, label="Q_in")
    axes[0].plot(t_hr[1:], np.diff(res.cum_out) / dt_frame, label="Q_out")
    axes[0].set_ylabel("m³/s")
    axes[0].legend()
    axes[1].plot(t_hr, res.storage)
    axes[1].set_ylabel("storage (m³)")
    axes[2].semilogy(t_hr[1:], np.maximum(np.nan_to_num(mass_error(res)[1:]), 1e-18))
    axes[2].set_ylabel("rel. mass error")
    finite = np.where(np.isfinite(res.dt_bound_min), res.dt_bound_min, np.nan)
    adv = np.where(np.isfinite(res.adv_bound_min), res.adv_bound_min, np.nan)
    axes[3].plot(t_hr[1:], finite[1:], label="min diffusive bound")
    axes[3].plot(t_hr[1:], adv[1:], label="min advective bound")
    axes[3].plot(t_hr[1:], res.max_dt[1:], label="max dt taken")
    axes[3].set_yscale("log")
    axes[3].set_ylabel("dt (s)")
    axes[3].legend()
    axes[4].semilogy(t_hr[1:], res.max_dhdt[1:], label="max |dh/dt| (m/s)")
    axes[4].semilogy(t_hr[1:], res.dq_rel[1:], label="dq_rel (per frame)")
    axes[4].semilogy(t_hr[1:], res.dq_rel_window[1:], label="dq_rel (~1 h window)")
    axes[4].set_ylabel("steady-state")
    axes[4].set_xlabel("t (hr)")
    axes[4].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"Saved timeseries to {path}")


def record_run(mesh, terrain, partition, hydro, rain, record, t_end):
    """Start or resume the recorded run and extend it to t_end (rounded up to whole
    frames, as run() does). Returns (RunResult of frames 0..t_end, wall time,
    substeps taken by this call)."""
    n_frames = int(np.ceil(t_end / record.frame_interval_s - 1e-9)) + 1
    sim, recorder = open_run(mesh, terrain, partition, hydro, rain, record)
    if sim.k > 0:
        print(f"Resuming {recorder.run_dir} at frame {sim.k} (t = {sim.t / 3600:.2f} h)")
    steps0, t0 = sim.steps, time.perf_counter()
    with recorder:
        while sim.k < n_frames - 1:
            frame = sim.advance()
            recorder.append(frame, sim.checkpoint())
    wall = time.perf_counter() - t0
    print(f"Recorded to {recorder.run_dir}")
    res = Recording(recorder.run_dir).to_run_result()
    # A run recorded further than this t_end: report up to t_end only.
    sliced = {
        f.name: getattr(res, f.name)[:n_frames]
        for f in dataclasses.fields(res) if f.name != "active_idx"
    }
    return dataclasses.replace(res, **sliced), wall, sim.steps - steps0


def main() -> None:
    """Parse args, build tiers, run, print stats, write optional outputs."""
    parser = argparse.ArgumentParser(description="Tier D Manning diffusive-wave QA run")
    parser.add_argument("--seed", type=int, default=0, help="mesh seed")
    parser.add_argument("--r", type=float, default=300.0)
    parser.add_argument("--R", type=float, default=25_000.0)
    # One flag per config field (rain_mm_hr -> --rain-mm-hr), generated so fields
    # added later can't silently be left at their defaults.
    for cls in CONFIG_CLASSES:
        for field in dataclasses.fields(cls):
            parser.add_argument(
                "--" + field.name.replace("_", "-"),
                type=type(field.default),
                default=field.default,
            )
    parser.add_argument("--t-end-hr", type=float, default=6.0)
    parser.add_argument("--frame-min", type=float, default=10.0)
    parser.add_argument("--snapshots", type=str, default=None, help="PNG output dir")
    parser.add_argument("--timeseries", type=str, default=None, help="PNG path")
    parser.add_argument("--no-record", action="store_true", help="run in memory only")
    parser.add_argument("--runs-root", type=str, default=RecordConfig.root)
    args = parser.parse_args()

    def config_of(cls):
        return cls(**{f.name: getattr(args, f.name) for f in dataclasses.fields(cls)})

    mesh = build_mesh(MeshConfig(mesh_seed=args.seed, r=args.r, R=args.R))
    terrain = build_terrain(mesh, config_of(TerrainConfig))
    partition = build_partition(mesh, terrain, config_of(PartitionConfig))
    hydro = config_of(HydroConfig)
    problem = Problem.from_tiers(mesh, terrain, partition)

    rain = UniformRain(hydro.rain_mm_hr, hydro.rain_ramp_s)
    record = RecordConfig(
        enabled=not args.no_record, frame_interval_s=args.frame_min * 60.0, root=args.runs_root
    )
    t_end = args.t_end_hr * 3600.0
    if record.enabled:
        res, wall, new_steps = record_run(mesh, terrain, partition, hydro, rain, record, t_end)
    else:
        t0 = time.perf_counter()
        res = run(problem, hydro, rain, t_end, record.frame_interval_s)
        wall, new_steps = time.perf_counter() - t0, int(res.n_steps[-1])

    steps = int(res.n_steps[-1])
    print(
        f"N={len(mesh.points)} active={partition.active_idx.size}  "
        f"t_end={res.t[-1] / 3600:.2f} h  substeps={steps}  "
        f"min diffusive bound={np.nanmin(res.dt_bound_min):.3g} s  "
        f"min advective bound={np.nanmin(res.adv_bound_min):.3g} s  "
        f"max dt taken={np.nanmax(res.max_dt):.3g} s\n"
        f"wall={wall:.2f} s  per-step={1e3 * wall / max(new_steps, 1):.3f} ms  "
        f"out/in={res.cum_out[-1] / res.cum_in[-1] if res.cum_in[-1] else float('nan'):.4f}  "
        f"max rel mass err={np.nanmax(mass_error(res), initial=0.0):.2e}  "
        f"min h={res.h.min():.2e} m"
    )

    if args.snapshots:
        save_snapshots(mesh, res, Path(args.snapshots))
    if args.timeseries:
        save_timeseries(res, args.timeseries)


if __name__ == "__main__":
    main()
