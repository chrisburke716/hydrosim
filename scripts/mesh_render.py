#!/usr/bin/env python3
"""One-off Tier A mesh visual QA render — not the interactive scrub viewer (that's
viz/, a later build step). Renders the Delaunay triangulation as a wireframe with
ring vertices colored distinctly, so spatially localized mesh defects (a cluster of
skinny triangles, a coverage gap, a lopsided ring) are visible at a glance — the kind
of thing the aggregate histograms in mesh_quality_report.py can't show.
"""
import argparse

import numpy as np
import pyvista as pv

from hydrosim.mesh.lloyd import lloyd_relax
from hydrosim.mesh.poisson import bridson_poisson_disk
from hydrosim.mesh.ring import ring_points
from hydrosim.mesh.triangulate import delaunay, to_pyvista


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier A mesh visual QA render")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--r", type=float, default=300.0)
    parser.add_argument("--R", type=float, default=25_000.0)
    parser.add_argument("--lloyd-max-iter", type=int, default=200)
    parser.add_argument("--lloyd-tol", type=float, default=0.01)
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Save a screenshot here instead of opening an interactive window.",
    )
    args = parser.parse_args()

    ring = ring_points(args.R, args.r)
    n_ring = len(ring)
    rng = np.random.default_rng(args.seed)
    points = bridson_poisson_disk(args.R, args.r, 30, rng, ring)
    points, _ = lloyd_relax(points, n_ring, args.lloyd_max_iter, args.lloyd_tol * args.r)

    tri = delaunay(points)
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
