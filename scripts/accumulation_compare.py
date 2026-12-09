#!/usr/bin/env python3
"""Accumulation vs simulated discharge on a recorded run (build step 9, DECISIONS #8).

Rebuilds the run's mesh / terrain / partition from its meta.json, builds the
accumulation diagnostic (hydrosim.diagnostics.accumulation) and compares it with the
sim's per-vertex through-flow at one frame (default: the last). Prints:

- conservation: accumulation arriving at the ocean vs rain over the island
- channels (open slope, drainage area >= --channel-km2) and lakes (closed basins):
  median |log10 flow / a| and the fraction within 10%
- the largest lakes: sim flow out of the lake vs accumulation routed out of it
- the top catchments (+ coastal remainder): area, rain in, the sim's net flux out
  across the whole catchment boundary and its ratio to rain in (-> 1 at steady
  state), and the share going straight to the ocean. Rivers cross the flood-tree
  divides, so "to ocean" alone is not a balance (accumulation.catchment_balance).

Writes into --out (default accumulation_<run key>/):
- panels.png: log10 a, log10 sim flow, log10(flow / a) on channels + lakes, scatter
- catchments.png: the top catchments in the shared viewer colours, numbered outlets
- with --timeseries, catchments_t.png: each top catchment's out/in over the run,
  with the global ~1 h mass imbalance (steady.py's criterion) for reference
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.tri import Triangulation

from hydrosim.config import HydroConfig, MeshConfig, PartitionConfig, TerrainConfig
from hydrosim.diagnostics import accumulation as acc
from hydrosim.hydro import steady
from hydrosim.hydro.partition import build_partition
from hydrosim.hydro.rain import mm_per_hr_to_m_per_s
from hydrosim.hydro.stepper import Problem
from hydrosim.mesh.state import build_mesh
from hydrosim.record import Recording
from hydrosim.terrain.state import build_terrain
from hydrosim.viz.colors import (
    CATCHMENT_COLORS,
    N_TOP_CATCHMENTS,
    REMAINDER_COLOR,
    SEABED_COLOR,
)


def tiers_from_run(rec: Recording):
    """(mesh, problem, hydro) rebuilt from the run's stored configs; raises if the
    rebuilt partition's key differs from the one the run recorded."""
    c = rec.meta["configs"]
    mesh = build_mesh(MeshConfig(**c["mesh"]))
    terrain = build_terrain(mesh, TerrainConfig(**c["terrain"]))
    partition = build_partition(mesh, terrain, PartitionConfig(**c["partition"]))
    if partition.key != rec.meta["partition_key"]:
        raise SystemExit("rebuilt partition key differs from the run's (code changed since?)")
    return mesh, Problem.from_tiers(mesh, terrain, partition), HydroConfig(**c["hydro"])


def full_h(problem: Problem, rec: Recording, k: int) -> np.ndarray:
    """(N,) float64 depth of recorded frame k (Dirichlet: sea_level - z)."""
    h = np.where(problem.dirichlet, problem.sea_level - problem.z, 0.0)
    h[problem.active_idx] = rec.h[k]
    return h


def log_ratio_stats(flow, a, mask) -> str:
    """One table cell: count, median |log10 flow/a| and fraction within 10% on mask."""
    if not mask.any():
        return "n=0"
    lr = np.abs(np.log10(flow[mask] / a[mask]))
    within = np.mean(np.abs(flow[mask] / a[mask] - 1.0) <= 0.1)
    return f"n={mask.sum():5d}  median |log10 flow/a| = {np.median(lr):.3f}  within 10%: {within:.1%}"


def print_tables(problem, state, cmp, n_lakes: int) -> None:
    """Print conservation, channel/lake agreement, the largest lakes and catchments."""
    act = problem.active_idx
    total = state.source[act].sum()
    print(f"conservation: a at ocean / rain on island - 1 = "
          f"{state.a[problem.dirichlet].sum() / total - 1:.1e}")
    print(f"sim flow to ocean / rain on island = {cmp.flow[problem.dirichlet].sum() / total:.4f}")
    print(f"channels  {log_ratio_stats(cmp.flow, state.a, cmp.channel)}")
    print(f"lakes     {log_ratio_stats(cmp.flow, state.a, cmp.lake)}")

    n_basins = state.basins.max() + 1
    if n_basins:
        cells = np.bincount(state.basins[state.basins >= 0], minlength=n_basins)
        print(f"\n{n_basins} closed basins; largest {min(n_lakes, n_basins)}:")
        print("  basin  cells   sim out (m3/s)  routed out (m3/s)  sim/routed  median|lr| inside")
        for b in np.argsort(-cells, kind="stable")[:n_lakes]:
            m = state.basins == b
            s = acc.sim_region_outflow(problem, cmp.q, m)
            r = acc.routed_region_outflow(state.routing, state.a, m)
            lr = np.median(np.abs(np.log10(cmp.flow[m] / state.a[m])))
            print(f"  {b:5d}  {cells[b]:5d}   {s:14.3f}  {r:17.3f}  {s / r:10.3f}  {lr:17.3f}")

    print(f"\n{len(state.outlets)} catchments; top {N_TOP_CATCHMENTS} + remainder:")
    print("     #   area (km2)  rain in (m3/s)  net out (m3/s)  out/in  to ocean / in")
    area = np.bincount(state.catchments[act], weights=problem.A[act], minlength=len(state.outlets))
    rows = [(str(i + 1), area[i], cmp.catch_in[i], cmp.catch_out[i], cmp.catch_ocean[i])
            for i in range(min(N_TOP_CATCHMENTS, len(area)))]
    rest = slice(N_TOP_CATCHMENTS, None)
    if len(area) > N_TOP_CATCHMENTS:
        rows.append(("rest", area[rest].sum(), cmp.catch_in[rest].sum(),
                     cmp.catch_out[rest].sum(), cmp.catch_ocean[rest].sum()))
    for name, ar, cin, cout, cocean in rows:
        print(f"  {name:>4}  {ar / 1e6:10.2f}  {cin:14.3f}  {cout:14.3f}  {cout / cin:6.3f}"
              f"  {cocean / cin:13.3f}")


def masked(tri: Triangulation, field: np.ndarray) -> Triangulation:
    """tri with every triangle touching a NaN of `field` masked out (tripcolor
    would otherwise draw their outlines). Callers still pass np.nan_to_num(field):
    the masked triangles' vertex values are ignored but must be finite."""
    t = Triangulation(tri.x, tri.y, tri.triangles)
    t.set_mask(np.isnan(field)[tri.triangles].any(axis=1))
    return t


def plot_panels(tri, problem, state, cmp, path: Path, title: str) -> None:
    """panels.png: log10 a, log10 sim flow, log10 ratio on channels + lakes, scatter."""
    land = ~problem.dirichlet
    with np.errstate(divide="ignore", invalid="ignore"):
        log_a = np.where(land, np.log10(state.a), np.nan)
        log_f = np.where(land, np.log10(cmp.flow), np.nan)
        ratio = np.where(cmp.channel | cmp.lake, np.log10(cmp.flow / state.a), np.nan)
    # Zero flow (a filling lake, dry start) gives -inf. In the log panels blank it
    # like the ocean (nan_to_num would turn it into -1.8e308, smeared by gouraud);
    # in the ratio panel it is the extreme "sim < a" case, so clip it to the scale.
    log_a, log_f = (np.where(np.isfinite(f), f, np.nan) for f in (log_a, log_f))
    ratio = np.clip(ratio, -1.0, 1.0)
    fig, axes = plt.subplots(2, 2, figsize=(13, 12))
    lo, hi = np.nanpercentile(log_a, [1, 100])
    for ax, field, name in ((axes[0, 0], log_a, "log10 accumulation a (m³/s)"),
                            (axes[0, 1], log_f, "log10 sim through-flow (m³/s)")):
        im = ax.tripcolor(masked(tri, field), np.nan_to_num(field), shading="gouraud",
                          cmap="viridis", vmin=lo, vmax=hi)
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(name)
    im = axes[1, 0].tripcolor(masked(tri, ratio), np.nan_to_num(ratio), shading="gouraud",
                              cmap="RdBu_r", vmin=-1, vmax=1)
    fig.colorbar(im, ax=axes[1, 0], shrink=0.8)
    axes[1, 0].set_title("log10(flow / a): channels + lakes (red: sim > a)")
    ax = axes[1, 1]
    hill = land & ~cmp.channel & ~cmp.lake
    for mask, color, name in ((hill, "#bbbbbb", "hillslope"), (cmp.channel, "#1f77b4", "channel"),
                              (cmp.lake, "#d62728", "lake")):
        ax.loglog(state.a[mask], cmp.flow[mask], ".", ms=2, color=color, label=name)
    lim = [np.nanmin(state.a[land]), np.nanmax(state.a[land])]
    ax.loglog(lim, lim, "k-", lw=0.8)
    ax.set_xlabel("accumulation a (m³/s)")
    ax.set_ylabel("sim through-flow (m³/s)")
    ax.legend(markerscale=5)
    for a_ in axes.flat[:3]:
        a_.set_aspect("equal")
        a_.set_axis_off()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_catchments(tri, problem, state, path: Path, title: str) -> None:
    """catchments.png: top catchments in the shared colours, numbered outlets."""
    idx = np.where(state.catchments < 0, N_TOP_CATCHMENTS + 1,
                   np.minimum(state.catchments, N_TOP_CATCHMENTS))
    cmap = ListedColormap(list(CATCHMENT_COLORS) + [REMAINDER_COLOR, SEABED_COLOR])
    fig, ax = plt.subplots(figsize=(10, 10))
    # Flat shading per triangle: the lowest colour index among its vertices (so a
    # triangle touching a top catchment takes its colour over the remainder's).
    ax.tripcolor(tri, facecolors=idx[tri.triangles].min(axis=1), cmap=cmap,
                 vmin=-0.5, vmax=N_TOP_CATCHMENTS + 1.5)
    with np.errstate(divide="ignore"):
        log_area = np.log10(np.where(problem.dirichlet, np.nan, state.area))
    lo = np.nanpercentile(log_area, 90)
    river = np.where(log_area >= lo, log_area, np.nan)
    ax.tripcolor(masked(tri, river), np.nan_to_num(river), shading="gouraud", cmap="Greys",
                 alpha=0.6)
    for i, v in enumerate(state.outlets[:N_TOP_CATCHMENTS]):
        x, y = problem.points[v]
        ax.plot(x, y, "o", ms=14, mfc="white", mec=CATCHMENT_COLORS[i], mew=2.5)
        ax.text(x, y, str(i + 1), ha="center", va="center", fontsize=8, weight="bold")
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_timeseries(problem, hydro, state, rec, channel_area, path: Path, title: str) -> None:
    """catchments_t.png: per-catchment imbalance over every frame vs global mass."""
    n_top = min(N_TOP_CATCHMENTS, len(state.outlets))
    ratios = np.full((rec.n_frames, n_top), np.nan)
    for k in range(rec.n_frames):
        cmp = acc.compare_frame(problem, hydro, state, full_h(problem, rec, k), channel_area)
        ratios[k] = cmp.catch_out[:n_top] / cmp.catch_in[:n_top]
    t = rec.scalars["t"] / 3600.0
    mass = steady.criterion_series(
        rec.scalars, rec.frame_interval, mm_per_hr_to_m_per_s(hydro.rain_mm_hr), "mass"
    )
    # Same scale as the global criterion: |in - out| / in, per catchment
    # (instantaneous) against the global one (~1 h window).
    fig, ax = plt.subplots(figsize=(11, 6))
    for i in range(n_top):
        ax.semilogy(t, np.abs(1.0 - ratios[:, i]), color=CATCHMENT_COLORS[i], label=str(i + 1))
    ax.semilogy(t, mass, "k-", lw=2, label="global (mass)")
    ax.set_ylabel("|rain in - net out| / rain in")
    ax.set_xlabel("t (h)")
    ax.legend(ncol=6, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    # Filling lakes carry zero through-flow mid-transient: log10(0) = -inf is meant
    # (an infinitely large |log ratio|, the lake taking everything), not an error.
    np.seterr(divide="ignore", invalid="ignore", over="ignore")
    parser = argparse.ArgumentParser(description="Accumulation vs simulated discharge")
    parser.add_argument("run", help="run directory (runs/<key>)")
    parser.add_argument("--frame", type=int, default=None, help="frame (default: last)")
    parser.add_argument("--out", type=str, default=None, help="output dir")
    parser.add_argument("--channel-km2", type=float, default=1.0,
                        help="drainage area above which an open-slope vertex is a channel")
    parser.add_argument("--lakes", type=int, default=5, help="largest lakes to tabulate")
    parser.add_argument("--timeseries", action="store_true",
                        help="also plot per-catchment out/in over every frame")
    args = parser.parse_args()

    rec = Recording(args.run)
    mesh, problem, hydro = tiers_from_run(rec)
    k = rec.n_frames - 1 if args.frame is None else args.frame
    if not 0 <= k < rec.n_frames:
        parser.error(f"--frame must be in 0..{rec.n_frames - 1}")
    state = acc.build_accumulation(problem, mm_per_hr_to_m_per_s(hydro.rain_mm_hr))
    channel_area = args.channel_km2 * 1e6
    cmp = acc.compare_frame(problem, hydro, state, full_h(problem, rec, k), channel_area)
    t_hr = rec.scalars["t"][k] / 3600.0
    terrain = rec.meta["configs"]["terrain"]
    title = (f"{terrain['generator']} seed {terrain['terrain_seed']}, "
             f"{'prefilled' if hydro.prefill else 'dry start'}, frame {k}, t = {t_hr:.1f} h")
    print(f"{args.run}: {title}")
    print_tables(problem, state, cmp, args.lakes)

    out = Path(args.out or f"accumulation_{Path(args.run).name}")
    out.mkdir(parents=True, exist_ok=True)
    tri = Triangulation(mesh.points[:, 0], mesh.points[:, 1], mesh.delaunay.simplices)
    plot_panels(tri, problem, state, cmp, out / "panels.png", title)
    plot_catchments(tri, problem, state, out / "catchments.png", f"catchments: {title}")
    if args.timeseries:
        plot_timeseries(problem, hydro, state, rec, channel_area, out / "catchments_t.png", title)
    print(f"\nwrote {out}/")


if __name__ == "__main__":
    main()
