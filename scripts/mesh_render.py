#!/usr/bin/env python3
"""One-off Tier A mesh visual QA render — not the interactive scrub viewer (that's
viz/, a later build step). Renders the Delaunay triangulation as a wireframe with
ring vertices colored distinctly, so spatially localized mesh defects (a cluster of
skinny triangles, a coverage gap, a lopsided ring) are visible at a glance — the kind
of thing the aggregate histograms in mesh_quality_report.py can't show.

Imports pyvista directly, as an accepted exception to the triangulate.py/viz/-only
rule (see triangulate.py's to_pyvista docstring) — this is a diagnostic script
outside the simulation/viz path, not simulation code.
"""
import argparse
import dataclasses

import numpy as np
import pyvista as pv

from hydrosim.config import MeshConfig
from hydrosim.mesh.state import run_mesh_pipeline
from hydrosim.mesh.triangulate import to_pyvista

_lloyd_defaults = {f.name: f.default for f in dataclasses.fields(MeshConfig)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier A mesh visual QA render")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--r", type=float, default=300.0)
    parser.add_argument("--R", type=float, default=25_000.0)
    parser.add_argument(
        "--lloyd-max-iter", type=int, default=_lloyd_defaults["lloyd_max_iter"]
    )
    parser.add_argument("--lloyd-tol", type=float, default=_lloyd_defaults["lloyd_tol"])
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Save a screenshot here instead of opening an interactive window.",
    )
    args = parser.parse_args()

    config = MeshConfig(
        mesh_seed=args.seed,
        r=args.r,
        R=args.R,
        lloyd_max_iter=args.lloyd_max_iter,
        lloyd_tol=args.lloyd_tol,
    )
    result = run_mesh_pipeline(config)
    points, n_ring, tri = result.points, result.n_ring, result.delaunay
    mesh = to_pyvista(points, tri)

    is_ring = np.zeros(len(points), dtype=np.uint8)
    is_ring[:n_ring] = 1
    mesh["is_ring"] = is_ring

    plotter = pv.Plotter(off_screen=args.output is not None)
    plotter.add_mesh(mesh, show_edges=True, style="wireframe", color="lightgray")
    plotter.add_points(
        mesh.points,
        scalars=is_ring,
        cmap=["steelblue", "crimson"],
        point_size=6,
        render_points_as_spheres=True,
        show_scalar_bar=False,
    )
    plotter.view_xy()
    plotter.camera.parallel_projection = True
    plotter.enable_parallel_projection()

    if args.output:
        plotter.screenshot(args.output)
        print(f"Saved screenshot to {args.output}")
    else:
        plotter.show()


if __name__ == "__main__":
    main()
