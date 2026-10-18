#!/usr/bin/env python3
"""One-off Tier B terrain visual QA render — not the interactive scrub viewer (that's
viz/, a later build step). Colors the mesh by bed elevation z with a colormap that
breaks at z = 0 (see split_cmap), overlays the z = 0 contour (the would-be coastline at default sea
level), and marks the ring vertices. Optionally writes a z-vs-rho scatter, which
shows monotonicity and the flat ring collar more directly than any 3D view.

Unlike mesh_render.py, this goes through the cached build_mesh/build_terrain path
on purpose, so a render also exercises real Tier B cache loading.

Imports pyvista directly, as an accepted exception to the triangulate.py/viz/-only
rule (see triangulate.py's to_pyvista docstring) — this is a diagnostic script
outside the simulation/viz path, not simulation code.
"""
import argparse
import dataclasses

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
import pyvista as pv

from hydrosim.config import MeshConfig, TerrainConfig
from hydrosim.mesh.state import build_mesh
from hydrosim.mesh.triangulate import to_pyvista
from hydrosim.terrain.state import build_terrain

_terrain_defaults = {f.name: f.default for f in dataclasses.fields(TerrainConfig)}


def save_profile(rho: np.ndarray, z: np.ndarray, n_ring: int, path: str) -> None:
    """Scatter z against rho = r / R, ring vertices highlighted."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(rho[n_ring:], z[n_ring:], s=2, color="steelblue", label="interior")
    ax.scatter(rho[:n_ring], z[:n_ring], s=6, color="crimson", label="ring")
    ax.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("rho = r / R")
    ax.set_ylabel("z (m)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Saved profile to {path}")


def split_cmap(zmin: float, zmax: float, n: int = 256) -> ListedColormap:
    """Blues below 0, warm colors above, with the break exactly at z = 0 for clim
    [zmin, zmax]. Unlike a symmetric diverging clim, this keeps a shallow ocean
    (-150 m vs +1000 m relief) visibly blue instead of washing it out to near-white."""
    if zmin >= 0.0 or zmax <= 0.0:
        return ListedColormap(plt.get_cmap("viridis")(np.linspace(0, 1, n)))
    n_neg = max(1, round(n * -zmin / (zmax - zmin)))
    neg = plt.get_cmap("Blues_r")(np.linspace(0.15, 0.75, n_neg))
    pos = plt.get_cmap("YlOrBr")(np.linspace(0.15, 0.95, n - n_neg))
    return ListedColormap(np.vstack([neg, pos]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier B terrain visual QA render")
    parser.add_argument("--seed", type=int, default=0, help="mesh seed")
    parser.add_argument("--r", type=float, default=300.0)
    parser.add_argument("--R", type=float, default=25_000.0)
    parser.add_argument("--generator", type=str, default=_terrain_defaults["generator"])
    parser.add_argument(
        "--terrain-seed", type=int, default=_terrain_defaults["terrain_seed"]
    )
    parser.add_argument("--relief", type=float, default=_terrain_defaults["relief"])
    parser.add_argument(
        "--ring-depth", type=float, default=_terrain_defaults["ring_depth"]
    )
    parser.add_argument(
        "--envelope-inner", type=float, default=_terrain_defaults["envelope_inner"]
    )
    parser.add_argument(
        "--envelope-outer", type=float, default=_terrain_defaults["envelope_outer"]
    )
    parser.add_argument("--view", choices=["top", "oblique"], default="top")
    parser.add_argument(
        "--warp",
        type=float,
        default=5.0,
        help="Vertical exaggeration for --view oblique (ignored for top).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Save a screenshot here instead of opening an interactive window.",
    )
    parser.add_argument(
        "--profile", type=str, default=None, help="Also save a z-vs-rho scatter here."
    )
    args = parser.parse_args()

    mesh_state = build_mesh(MeshConfig(mesh_seed=args.seed, r=args.r, R=args.R))
    terrain = build_terrain(
        mesh_state,
        TerrainConfig(
            generator=args.generator,
            terrain_seed=args.terrain_seed,
            relief=args.relief,
            ring_depth=args.ring_depth,
            envelope_inner=args.envelope_inner,
            envelope_outer=args.envelope_outer,
        ),
    )
    z, n_ring = terrain.z, mesh_state.n_ring
    rho = np.hypot(mesh_state.points[:, 0], mesh_state.points[:, 1]) / args.R
    print(
        f"N={len(z)}  z range [{z.min():.1f}, {z.max():.1f}] m  "
        f"ring z [{z[:n_ring].min():.1f}, {z[:n_ring].max():.1f}] m"
    )

    if args.profile:
        save_profile(rho, z, n_ring, args.profile)

    surface = to_pyvista(mesh_state.points, mesh_state.delaunay)
    surface["z"] = z
    coastline = surface.contour([0.0], scalars="z")

    if args.view == "oblique":
        surface = surface.warp_by_scalar("z", factor=args.warp)
        coastline = coastline.warp_by_scalar("z", factor=args.warp)

    plotter = pv.Plotter(off_screen=args.output is not None)
    zmin, zmax = float(z.min()), float(z.max())
    plotter.add_mesh(surface, scalars="z", cmap=split_cmap(zmin, zmax), clim=[zmin, zmax])
    if coastline.n_points:
        plotter.add_mesh(coastline, color="black", line_width=3)
    plotter.add_points(
        surface.points[:n_ring],
        color="crimson",
        point_size=4,
        render_points_as_spheres=True,
    )
    if args.view == "top":
        plotter.view_xy()
        plotter.enable_parallel_projection()
    else:
        plotter.view_isometric()

    if args.output:
        plotter.screenshot(args.output)
        print(f"Saved screenshot to {args.output}")
    else:
        plotter.show()


if __name__ == "__main__":
    main()
