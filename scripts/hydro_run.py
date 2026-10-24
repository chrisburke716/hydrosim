#!/usr/bin/env python3
"""Tier D QA run (build steps 4-5): rain on a dry island, Manning-K diffusive wave.

Builds mesh -> terrain -> partition (cached Tier A/B path), runs the stepper from a
dry start, and prints run statistics (wall time, substeps, dt range, per-step cost,
diffusive and advective bounds, final mass-balance error). Records to
runs/<run_key>/ by default (hydrosim.record): an existing run with the same
parameters is resumed and extended to --t-end-hr rather than recomputed (stats then
cover the whole run; wall time and per-step cost only this invocation's substeps).
--no-record runs in memory instead. --until-steady stops at the first frame where
the steady-state criterion (hydrosim.hydro.steady; --steady-criterion, --steady-tol)
drops below tol, with --t-end-hr then a cap (default 240 h). Optionally writes:

- --snapshots DIR: top-view PNGs of water depth at ~4 frames (log colour scale;
  dry cells tan, ocean navy).
- --timeseries PATH: Q_in / Q_out, storage, relative mass error, dt and the
  steady-state criteria vs time.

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
from hydrosim.hydro import steady
from hydrosim.hydro.rain import UniformRain, mm_per_hr_to_m_per_s
from hydrosim.hydro.stepper import Problem, RunResult, Simulation, frames_to_result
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


def save_timeseries(res: RunResult, path: str, frame_interval: float, rain_m_s: float) -> None:
    """Q_in/Q_out (frame-averaged), storage, mass error, dt, and the steady-state
    criteria (hydrosim.hydro.steady, ~1 h windows) plus per-frame dq_rel vs time."""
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
    labels = {"mass": "|ΔI − ΔO| / ΔI", "dhdt": "max |dh/dt| / rain", "dq": "dq_rel (~1 h)"}
    for name in steady.CRITERIA:
        series = steady.criterion_series(res, frame_interval, rain_m_s, name)
        axes[4].semilogy(t_hr[1:], series[1:], label=labels[name])
    axes[4].semilogy(t_hr[1:], res.dq_rel[1:], label="dq_rel (per frame)", lw=0.6, alpha=0.6)
    axes[4].set_ylabel("steady-state (~1 h)")
    axes[4].set_xlabel("t (hr)")
    axes[4].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"Saved timeseries to {path}")


def first_steady(scalars, frame_interval: float, stop) -> int | None:
    """steady.first_steady with stop = (criterion, tol, rain_m_s)."""
    criterion, tol, rain_m_s = stop
    return steady.first_steady(scalars, frame_interval, rain_m_s, criterion, tol)


def slice_frames(res: RunResult, n: int) -> RunResult:
    """Frames 0 .. n - 1 of res."""
    return dataclasses.replace(res, **{
        f.name: getattr(res, f.name)[:n] for f in dataclasses.fields(res) if f.name != "active_idx"
    })


def record_run(mesh, terrain, partition, hydro, rain, record, t_end, stop=None):
    """Start or resume the recorded run and extend it to t_end (rounded up to whole
    frames, as run() does) or, given stop = (criterion, tol, rain_m_s), to the first
    steady frame if that comes sooner (frames already recorded count). Returns
    (RunResult of frames 0..end, wall time, substeps taken by this call, steady
    frame or None)."""
    n_frames = int(np.ceil(t_end / record.frame_interval_s - 1e-9)) + 1
    sim, recorder = open_run(mesh, terrain, partition, hydro, rain, record)
    if sim.k > 0:
        print(f"Resuming {recorder.run_dir} at frame {sim.k} (t = {sim.t / 3600:.2f} h)")
    steps0, t0 = sim.steps, time.perf_counter()
    k_steady = None
    with recorder:
        rec = Recording(recorder.run_dir)
        while True:
            if stop is not None:
                k_steady = first_steady(rec.scalars, record.frame_interval_s, stop)
                if k_steady is not None and k_steady < n_frames:
                    break
                k_steady = None
            if sim.k >= n_frames - 1:
                break
            recorder.append(sim.advance(), sim.checkpoint())
            rec.refresh()
    wall = time.perf_counter() - t0
    print(f"Recorded to {recorder.run_dir}")
    res = Recording(recorder.run_dir).to_run_result()
    # A run recorded further than this t_end (or than the steady frame): report up
    # to there only.
    end = n_frames if k_steady is None else k_steady + 1
    return slice_frames(res, end), wall, sim.steps - steps0, k_steady


def memory_run(problem, hydro, rain, frame_interval, t_end, stop=None):
    """In-memory equivalent of record_run (no resume): the stepper.run() loop, with
    the same optional steady stop. Returns (RunResult, wall, substeps, steady frame
    or None)."""
    n_frames = int(np.ceil(t_end / frame_interval - 1e-9)) + 1
    t0 = time.perf_counter()
    sim = Simulation(problem, hydro, rain, frame_interval)
    act = problem.active_idx
    frames, rows = [], []
    k_steady = None
    columns = {name: [] for name in ("cum_in", "cum_out", "max_dhdt", "dq_rel_window")}
    while True:
        frame = sim.initial_frame() if not frames else sim.advance()
        rows.append(frame.h[act].astype(np.float32))
        frames.append(dataclasses.replace(frame, h=None))
        for name, values in columns.items():
            values.append(getattr(frame, name))
        if stop is not None:
            arrays = {name: np.array(values) for name, values in columns.items()}
            k_steady = first_steady(arrays, frame_interval, stop)
            if k_steady is not None:
                break
        if sim.k >= n_frames - 1:
            break
    wall = time.perf_counter() - t0
    return frames_to_result(frames, act, np.array(rows)), wall, sim.steps, k_steady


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
            flag = "--" + field.name.replace("_", "-")
            if isinstance(field.default, bool):  # type=bool would parse "False" as True
                parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=field.default)
            else:
                parser.add_argument(flag, type=type(field.default), default=field.default)
    parser.add_argument("--t-end-hr", type=float, default=None,
                        help="end time; a cap with --until-steady (default 6, or 240 then)")
    parser.add_argument("--frame-min", type=float, default=10.0)
    parser.add_argument("--snapshots", type=str, default=None, help="PNG output dir")
    parser.add_argument("--timeseries", type=str, default=None, help="PNG path")
    parser.add_argument("--no-record", action="store_true", help="run in memory only")
    parser.add_argument("--runs-root", type=str, default=RecordConfig.root)
    parser.add_argument("--until-steady", action="store_true",
                        help="stop at the first steady frame (see hydrosim.hydro.steady)")
    parser.add_argument("--steady-criterion", choices=steady.CRITERIA, default=steady.DEFAULT_CRITERION)
    parser.add_argument("--steady-tol", type=float, default=steady.DEFAULT_TOL)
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
    t_end_hr = args.t_end_hr if args.t_end_hr is not None else (240.0 if args.until_steady else 6.0)
    if not t_end_hr >= 0.0:
        parser.error(f"--t-end-hr must be >= 0, got {t_end_hr}")
    t_end = t_end_hr * 3600.0
    rain_m_s = mm_per_hr_to_m_per_s(hydro.rain_mm_hr)
    stop = (args.steady_criterion, args.steady_tol, rain_m_s) if args.until_steady else None
    if record.enabled:
        res, wall, new_steps, k_steady = record_run(
            mesh, terrain, partition, hydro, rain, record, t_end, stop
        )
    else:
        res, wall, new_steps, k_steady = memory_run(
            problem, hydro, rain, record.frame_interval_s, t_end, stop
        )
    if stop is not None:
        if k_steady is None:
            print(f"Not steady by the {t_end_hr:g} h cap ({args.steady_criterion} >= {args.steady_tol:g})")
        else:
            print(f"Steady at t = {res.t[k_steady] / 3600:.2f} h "
                  f"({args.steady_criterion} < {args.steady_tol:g}, frame {k_steady})")

    steps = int(res.n_steps[-1])
    per_step = f"{1e3 * wall / new_steps:.3f} ms" if new_steps else "n/a (nothing new to run)"
    print(
        f"N={len(mesh.points)} active={partition.active_idx.size}  "
        f"t_end={res.t[-1] / 3600:.2f} h  substeps={steps}  "
        f"min diffusive bound={np.nanmin(res.dt_bound_min):.3g} s  "
        f"min advective bound={np.nanmin(res.adv_bound_min):.3g} s  "
        f"max dt taken={np.nanmax(res.max_dt):.3g} s\n"
        f"wall={wall:.2f} s  per-step={per_step}  "
        f"out/in={res.cum_out[-1] / res.cum_in[-1] if res.cum_in[-1] else float('nan'):.4f}  "
        f"max rel mass err={np.nanmax(mass_error(res), initial=0.0):.2e}  "
        f"min h={res.h.min():.2e} m"
    )

    if args.snapshots:
        save_snapshots(mesh, res, Path(args.snapshots))
    if args.timeseries:
        save_timeseries(res, args.timeseries, record.frame_interval_s, rain_m_s)


if __name__ == "__main__":
    main()
