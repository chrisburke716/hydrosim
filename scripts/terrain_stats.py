#!/usr/bin/env python3
"""Tier B terrain statistics for QA (build step 8): one table row per terrain seed or
per --sweep value, for judging generator parameters (chiefly how many closed basins
a terrain makes, and how long they would take to fill).

Columns:
    zmax, peak/relief  highest bed (m) and its fraction of --relief
    land%              area fraction of the disc that is active (not Dirichlet ocean)
    coast              z = sea-level contour length / circumference of the circle of
                       equal land area (1 = circular coast; the warp raises it)
    lam/2r             finest octave wavelength over 2r (< 1: octaves past Nyquist)
    basins             closed depressions (priority flood from the Dirichlet set)
    bas%               their area as a fraction of the land
    V km3              their total volume below spill level
    big%               largest basin's area fraction of the land
    fill yr            rain-only fill time of all basins, V / (rain x area), as a
                       range: lo = all land rain reaches a basin, hi = only rain
                       falling on the basins themselves does
    aniso              max / min bin of a |grad z|-weighted 12-bin histogram of
                       gradient direction (mod 180 deg) over rho < envelope_inner
                       (~1 for isotropic noise; lattice artefacts raise it)
    gen ms             generator time (not the cache)

Evaluates the generator directly rather than through build_terrain, so sweeps don't
fill the terrain cache.
"""
import argparse
import dataclasses
import time

import numpy as np

from hydrosim.config import MeshConfig, PartitionConfig, TerrainConfig
from hydrosim.diagnostics.depressions import basin_labels, spill_surface
from hydrosim.hydro.partition import build_partition
from hydrosim.mesh.state import build_mesh
from hydrosim.terrain.envelope import radial_fraction
from hydrosim.terrain.generators import get_generator
from hydrosim.terrain.noise import LACUNARITY
from hydrosim.terrain.state import TerrainState, terrain_key


def contour_length(points: np.ndarray, tris: np.ndarray, z: np.ndarray, level: float) -> float:
    """Length (m) of the piecewise-linear level set z = level over the triangulation."""
    zt = z[tris] - level
    crossings = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        za, zb = zt[:, a], zt[:, b]
        hit = (za > 0) != (zb > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            t = np.where(hit, za / (za - zb), np.nan)
        pa, pb = points[tris[:, a]], points[tris[:, b]]
        crossings.append(pa + t[:, None] * (pb - pa))
    c = np.stack(crossings, axis=1)  # (n_tri, 3 edges, 2), NaN where no crossing
    ok = ~np.isnan(c[..., 0])
    two = ok.sum(axis=1) == 2  # a level set crosses exactly two edges of a triangle
    seg = c[two][ok[two]].reshape(-1, 2, 2)
    return float(np.linalg.norm(seg[:, 0] - seg[:, 1], axis=1).sum())


def anisotropy(points: np.ndarray, tris: np.ndarray, z: np.ndarray, mask: np.ndarray) -> float:
    """max / min of a 12-bin |grad z|-weighted histogram of per-triangle gradient
    direction (mod pi), over triangles whose vertices are all in mask."""
    tris = tris[mask[tris].all(axis=1)]
    p0, p1, p2 = (points[tris[:, k]] for k in range(3))
    e1, e2 = p1 - p0, p2 - p0
    dz1, dz2 = z[tris[:, 1]] - z[tris[:, 0]], z[tris[:, 2]] - z[tris[:, 0]]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    gx = (dz1 * e2[:, 1] - dz2 * e1[:, 1]) / det
    gy = (dz2 * e1[:, 0] - dz1 * e2[:, 0]) / det
    hist, _ = np.histogram(np.mod(np.arctan2(gy, gx), np.pi), bins=12, range=(0, np.pi),
                           weights=np.hypot(gx, gy))
    return float(hist.max() / hist.min()) if hist.min() > 0 else np.nan  # empty bin


def stats_row(mesh, config: TerrainConfig, sea_level: float, rain_mm_hr: float) -> dict:
    """One table row for `config` on `mesh`."""
    x, y = mesh.points.T
    R = mesh.config.R
    t0 = time.perf_counter()
    z = get_generator(config.generator)(x, y, R, config, np.random.default_rng(config.terrain_seed))
    gen_ms = 1e3 * (time.perf_counter() - t0)
    terrain = TerrainState(z=z, config=config, key=terrain_key(mesh, config))
    partition = build_partition(mesh, terrain, PartitionConfig(sea_level=sea_level))
    indptr, indices = mesh.csr_pattern
    fill = spill_surface(z, indptr, indices, partition.dirichlet, sea_level)
    labels = basin_labels(fill, z, indptr, indices)
    A = np.where(mesh.interior_mask, mesh.A, 0.0)

    # Land = the active (non-Dirichlet) set, so inland sub-sea basins count as land,
    # as they do for the solver and the basin stats below.
    land_area = A[~partition.dirichlet].sum()
    in_basin = labels >= 0
    basin_area = A[in_basin].sum()
    volume = (A * np.where(in_basin, fill - z, 0.0)).sum()
    big = np.bincount(labels[in_basin], weights=A[in_basin]).max() if in_basin.any() else 0.0
    rain = rain_mm_hr / 1000.0 / 3600.0  # m/s
    year = 365.25 * 86400.0
    tris = mesh.delaunay.simplices
    rho = radial_fraction(x, y, R)
    lam_min = config.base_wavelength / LACUNARITY ** (config.octaves - 1)
    return {
        "zmax": z.max(), "peak": z.max() / config.relief,
        "land": 100 * land_area / (np.pi * R**2),
        "coast": contour_length(mesh.points, tris, z, sea_level) / (2 * np.sqrt(np.pi * land_area)),
        "lam": lam_min / (2 * mesh.config.r),
        "basins": int(labels.max() + 1),
        "bas": 100 * basin_area / land_area, "V": volume / 1e9, "big": 100 * big / land_area,
        "fill_lo": volume / (rain * land_area) / year if rain else np.nan,
        "fill_hi": volume / (rain * basin_area) / year if rain and basin_area else np.nan,
        "aniso": anisotropy(mesh.points, tris, z, rho < config.envelope_inner),
        "gen": gen_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier B terrain statistics")
    parser.add_argument("--seed", type=int, default=0, help="mesh seed")
    parser.add_argument("--r", type=float, default=300.0)
    parser.add_argument("--R", type=float, default=25_000.0)
    fields = dataclasses.fields(TerrainConfig)
    for f in fields:
        default = "ridged" if f.name == "generator" else f.default
        parser.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=default)
    parser.add_argument("--terrain-seeds", type=int, nargs="+", default=None,
                        help="one row per terrain seed (default: just --terrain-seed)")
    parser.add_argument("--sweep", nargs="+", default=None, metavar=("FIELD", "VALUE"),
                        help="FIELD v1 v2 ...: one row per value (x each terrain seed)")
    parser.add_argument("--sea-level", type=float, default=PartitionConfig.sea_level)
    parser.add_argument("--rain-mm-hr", type=float, default=10.0, help="for the fill time")
    args = parser.parse_args()

    mesh = build_mesh(MeshConfig(mesh_seed=args.seed, r=args.r, R=args.R))
    base = TerrainConfig(**{f.name: getattr(args, f.name) for f in fields})
    seeds = args.terrain_seeds or [base.terrain_seed]
    if args.sweep:
        name, *raw = args.sweep
        if not raw:
            parser.error("--sweep needs FIELD and at least one value")
        if name not in {f.name for f in fields}:
            parser.error(f"--sweep: {name!r} is not a TerrainConfig field")
        kind = type(getattr(base, name))
        configs = [(f"{name}={v}", dataclasses.replace(base, **{name: kind(v)})) for v in raw]
    else:
        configs = [("", base)]
    print(f"N={len(mesh.points)}  r={args.r:g} m  R={args.R:g} m  generator={base.generator}")

    hdr = (f"{'row':>18} {'seed':>4} {'zmax':>6} {'pk/rel':>6} {'land%':>6} {'coast':>5} "
           f"{'lam/2r':>6} {'basins':>6} {'bas%':>5} {'V km3':>7} {'big%':>5} "
           f"{'fill yr lo-hi':>15} {'aniso':>5} {'gen ms':>6}")
    print(hdr)
    for label, cfg in configs:
        for s in seeds:
            r = stats_row(mesh, dataclasses.replace(cfg, terrain_seed=s), args.sea_level, args.rain_mm_hr)
            fill = f"{r['fill_lo']:.2g}-{r['fill_hi']:.2g}"
            print(f"{label:>18} {s:>4} {r['zmax']:>6.0f} {r['peak']:>6.2f} {r['land']:>6.1f} "
                  f"{r['coast']:>5.2f} {r['lam']:>6.2f} {r['basins']:>6} {r['bas']:>5.1f} "
                  f"{r['V']:>7.3f} {r['big']:>5.1f} {fill:>15} {r['aniso']:>5.2f} {r['gen']:>6.1f}",
                  flush=True)


if __name__ == "__main__":
    main()
