#!/usr/bin/env python3
"""One-off Tier C partition visual QA render (build step 3's "Dirichlet-mask
visualization"). Colours every vertex by partition category:

- ocean: ring-connected, below sea level, Dirichlet (eta pinned)
- land: active, z >= sea level
- endorheic: active but below sea level (closed basin, must NOT be ocean)

Overlays the z = sea_level contour, the ring vertices, and the Dirichlet-coupling
edges (one active endpoint, one Dirichlet): where outflow will leave the active
domain in Tier D, so a gap or a stray inland edge is the bug to look for.

Goes through the cached build_mesh/build_terrain path, like terrain_render.py.
Imports pyvista directly, as an accepted exception to the triangulate.py/viz/-only
rule (see triangulate.py's to_pyvista docstring) — this is a diagnostic script
outside the simulation/viz path, not simulation code.
"""
import argparse
import dataclasses

import numpy as np
import pyvista as pv
from matplotlib.colors import ListedColormap

from hydrosim.config import MeshConfig, PartitionConfig, TerrainConfig
from hydrosim.hydro.partition import build_partition
from hydrosim.mesh.state import build_mesh
from hydrosim.mesh.triangulate import to_pyvista
from hydrosim.terrain.state import build_terrain

# Category codes -> colours (index order matters: it is the colormap order).
OCEAN, LAND, ENDORHEIC = 0, 1, 2
CATEGORY_CMAP = ListedColormap(["#3b75af", "#d9c89e", "#e7298a"])


def coupling_edges(
    indptr: np.ndarray, indices: np.ndarray, dirichlet: np.ndarray
) -> np.ndarray:
    """(M, 2) undirected edges with exactly one Dirichlet endpoint, each once."""
    rows = np.repeat(np.arange(len(dirichlet)), np.diff(indptr))
    keep = (rows < indices) & (dirichlet[rows] != dirichlet[indices])
    return np.column_stack([rows[keep], indices[keep]])


def main() -> None:
    """Parse args, build mesh + terrain + partition, print counts, render."""
    parser = argparse.ArgumentParser(description="Tier C partition visual QA render")
    parser.add_argument("--seed", type=int, default=0, help="mesh seed")
    parser.add_argument("--r", type=float, default=300.0)
    parser.add_argument("--R", type=float, default=25_000.0)
    # One flag per TerrainConfig / PartitionConfig field (ring_depth -> --ring-depth),
    # generated so fields added later can't silently be left at their defaults.
    terrain_fields = dataclasses.fields(TerrainConfig)
    partition_fields = dataclasses.fields(PartitionConfig)
    for field in (*terrain_fields, *partition_fields):
        parser.add_argument(
            "--" + field.name.replace("_", "-"),
            type=type(field.default),
            default=field.default,
        )
    parser.add_argument(
        "--no-edges", action="store_true", help="Skip the coupling-edge overlay."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Save a screenshot here instead of opening an interactive window.",
    )
    args = parser.parse_args()

    mesh_state = build_mesh(MeshConfig(mesh_seed=args.seed, r=args.r, R=args.R))
    terrain = build_terrain(
        mesh_state,
        TerrainConfig(**{f.name: getattr(args, f.name) for f in terrain_fields}),
    )
    part_config = PartitionConfig(
        **{f.name: getattr(args, f.name) for f in partition_fields}
    )
    part = build_partition(mesh_state, terrain, part_config)

    z, sea = terrain.z, part_config.sea_level
    category = np.full(len(z), LAND)
    category[part.dirichlet] = OCEAN
    category[~part.dirichlet & (z < sea)] = ENDORHEIC
    indptr, indices = mesh_state.csr_pattern
    edges = coupling_edges(indptr, indices, part.dirichlet)
    print(
        f"N={len(z)}  dirichlet={int(part.dirichlet.sum())}  "
        f"active={part.active_idx.size}  "
        f"endorheic={int((category == ENDORHEIC).sum())}  "
        f"coupling edges={len(edges)}  key={part.key}"
    )

    surface = to_pyvista(mesh_state.points, mesh_state.delaunay)
    surface["category"] = category.astype(float)
    surface["z"] = z
    shoreline = surface.contour([sea], scalars="z")

    plotter = pv.Plotter(off_screen=args.output is not None)
    plotter.add_mesh(
        surface,
        scalars="category",
        cmap=CATEGORY_CMAP,
        clim=[OCEAN - 0.5, ENDORHEIC + 0.5],
        # Map after interpolating so category boundaries are sharp mid-triangle
        # lines rather than smeared colour blends.
        interpolate_before_map=True,
        show_scalar_bar=False,
    )
    if shoreline.n_points:
        plotter.add_mesh(shoreline, color="black", line_width=2)
    if not args.no_edges and len(edges):
        # Lift slightly above the surface so the lines aren't z-fought away.
        pts = surface.points.copy()
        pts[:, 2] += 1.0
        lines = np.column_stack([np.full(len(edges), 2), edges]).ravel()
        plotter.add_mesh(pv.PolyData(pts, lines=lines), color="gold", line_width=2)
    plotter.add_points(
        surface.points[: mesh_state.n_ring],
        color="crimson",
        point_size=4,
        render_points_as_spheres=True,
    )
    plotter.view_xy()
    plotter.enable_parallel_projection()

    if args.output:
        plotter.screenshot(args.output)
        print(f"Saved screenshot to {args.output}")
    else:
        plotter.show()


if __name__ == "__main__":
    main()
