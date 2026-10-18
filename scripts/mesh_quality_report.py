#!/usr/bin/env python3
"""Tier A mesh quality report (docs/HYDROSIM_PLAN.md #6, item 1).

Builds one mesh and prints/plots quality metrics for human review — unlike
tests/test_mesh.py's acceptance checks, these have no single pass/fail threshold.
Calls mesh.state.run_mesh_pipeline (uncached) rather than build_mesh, since it needs
the Lloyd displacement log, which build_mesh deliberately doesn't return (see
build_mesh's docstring), and since a one-off diagnostic run has no reason to
populate the mesh cache.
"""
import argparse
import dataclasses

import matplotlib.pyplot as plt
import numpy as np

from hydrosim.config import MeshConfig
from hydrosim.mesh.state import run_mesh_pipeline

_lloyd_defaults = {f.name: f.default for f in dataclasses.fields(MeshConfig)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier A mesh quality report")
    parser.add_argument("--seed", type=int, default=0)
    # Defaults sit inside the scale targets in docs/HYDROSIM_PLAN.md #5 (50 km domain,
    # 200-500 m spacing); override with smaller values for a faster local check, since
    # Lloyd relaxation re-solves a full Voronoi diagram every iteration.
    parser.add_argument("--r", type=float, default=300.0)
    parser.add_argument("--R", type=float, default=25_000.0)
    parser.add_argument(
        "--lloyd-max-iter", type=int, default=_lloyd_defaults["lloyd_max_iter"]
    )
    parser.add_argument("--lloyd-tol", type=float, default=_lloyd_defaults["lloyd_tol"])
    parser.add_argument("--output", type=str, default="mesh_quality_report.png")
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
    indptr, indices = result.csr_pattern
    A, interior_mask = result.A, result.interior_mask
    displacement_log = result.lloyd_displacement_log

    n = len(points)
    valence = indptr[1:] - indptr[:-1]

    # Min interior angle per triangle, in degrees, for a human-readable sliver check
    # (distinct from mesh.geometry.edge_weights' cotangents, which need radians and
    # the opposite-vertex angle rather than a triangle's own minimum).
    min_angles = []
    for simplex in tri.simplices:
        p0, p1, p2 = points[simplex]
        angles = []
        for a, b, c in ((p0, p1, p2), (p1, p2, p0), (p2, p0, p1)):
            v1, v2 = b - a, c - a
            cos_t = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            angles.append(np.degrees(np.arccos(np.clip(cos_t, -1.0, 1.0))))
        min_angles.append(min(angles))
    min_angles = np.array(min_angles)

    edge_vecs = []
    for i in range(n):
        for pos in range(indptr[i], indptr[i + 1]):
            j = indices[pos]
            if j > i:
                edge_vecs.append(points[j] - points[i])
    edge_vecs = np.array(edge_vecs)
    edge_angles = np.degrees(np.arctan2(edge_vecs[:, 1], edge_vecs[:, 0])) % 180

    interior_A = A[interior_mask]

    print(f"N points: {n} (ring: {n_ring}, interior: {interior_mask.sum()})")
    print(f"N triangles: {len(tri.simplices)}")
    print(
        f"Lloyd iterations: {len(displacement_log)}, "
        f"final mean displacement: {displacement_log[-1]:.4f}"
    )
    print(f"Valence: min={valence.min()}, max={valence.max()}, mean={valence.mean():.2f}")
    print(
        f"Min triangle angle: {min_angles.min():.2f} deg "
        f"(mean of per-triangle min: {min_angles.mean():.2f} deg)"
    )
    print(f"A_i max/min ratio (interior): {interior_A.max() / interior_A.min():.3f}")
    print(
        f"Interior area sum: {interior_A.sum():.1f} "
        f"vs domain pi*R^2: {np.pi * args.R**2:.1f}"
    )

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    axes[0, 0].hist(valence, bins=np.arange(valence.min(), valence.max() + 2) - 0.5)
    axes[0, 0].set_title("Valence histogram")
    axes[0, 0].set_xlabel("neighbors per vertex")

    axes[0, 1].hist(min_angles, bins=40)
    axes[0, 1].set_title("Min triangle angle per triangle (deg)")

    axes[1, 0].hist(edge_angles, bins=36)
    axes[1, 0].set_title("Edge direction histogram (deg, mod 180)")

    axes[1, 1].plot(displacement_log, marker="o")
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_title("Lloyd mean displacement per iteration")
    axes[1, 1].set_xlabel("iteration")

    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"Saved figure to {args.output}")


if __name__ == "__main__":
    main()
