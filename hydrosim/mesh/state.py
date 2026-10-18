from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay

from hydrosim import cache
from hydrosim.config import MeshConfig
from hydrosim.mesh.geometry import build_csr, cell_areas, edge_weights
from hydrosim.mesh.lloyd import lloyd_relax
from hydrosim.mesh.poisson import bridson_poisson_disk
from hydrosim.mesh.ring import ring_points
from hydrosim.mesh.triangulate import delaunay as build_delaunay

_CACHE_DIR = Path("cache")
_POISSON_K = 30


@dataclass(frozen=True)
class MeshState:
    """The single Tier A artifact (docs/HYDROSIM_PLAN.md #3) — everything downstream
    (terrain, hydro, viz) consumes this rather than touching mesh/* directly.

    points: all vertices, ring first — points[:n_ring] are the pinned ring vertices.
    delaunay: reconstructed from `points` on every build_mesh call (cheap), not
        cached directly, since it isn't a plain ndarray (see cache.load_or_build).
    csr_pattern, w, A: see mesh.geometry.build_csr/edge_weights/cell_areas.
    interior_mask: True where A is defined (bounded Voronoi cell) — use this rather
        than checking A for NaN inline.
    config: the MeshConfig this mesh was built from (downstream tiers need e.g. R).
    key: this mesh's Tier A cache key (see mesh_key) — downstream tiers fold it into
        their own keys so any Tier A change invalidates them automatically.
    """

    config: MeshConfig
    key: str
    points: np.ndarray
    n_ring: int
    delaunay: Delaunay
    csr_pattern: tuple[np.ndarray, np.ndarray]
    w: np.ndarray
    A: np.ndarray
    interior_mask: np.ndarray


@dataclass
class MeshPipelineResult:
    """Everything run_mesh_pipeline produces, including the Lloyd displacement log
    that MeshState deliberately omits (see build_mesh's docstring)."""

    points: np.ndarray
    n_ring: int
    delaunay: Delaunay
    csr_pattern: tuple[np.ndarray, np.ndarray]
    w: np.ndarray
    A: np.ndarray
    interior_mask: np.ndarray
    lloyd_displacement_log: list[float]


def run_mesh_pipeline(config: MeshConfig) -> MeshPipelineResult:
    """Runs ring -> Bridson -> Lloyd -> Delaunay -> geometry once, uncached.

    The single source of truth for the Tier A pipeline and its non-MeshConfig
    tuning knob (_POISSON_K) — build_mesh below wraps this with caching, and the
    QA scripts (mesh_quality_report.py, mesh_render.py) call it directly, so the
    pipeline and its defaults only exist in one place.
    """
    ring = ring_points(config.R, config.r)
    n_ring = len(ring)
    rng = np.random.default_rng(config.mesh_seed)
    points = bridson_poisson_disk(config.R, config.r, _POISSON_K, rng, ring)
    points, displacement_log = lloyd_relax(
        points, n_ring, config.lloyd_max_iter, config.lloyd_tol * config.r
    )

    tri = build_delaunay(points)
    indptr, indices = build_csr(tri)
    w = edge_weights(points, tri, (indptr, indices))
    A = cell_areas(points)
    interior_mask = ~np.isnan(A)

    return MeshPipelineResult(
        points=points,
        n_ring=n_ring,
        delaunay=tri,
        csr_pattern=(indptr, indices),
        w=w,
        A=A,
        interior_mask=interior_mask,
        lloyd_displacement_log=displacement_log,
    )


def mesh_key(config: MeshConfig) -> str:
    """Tier A cache key: every MeshConfig field plus `_POISSON_K`. Downstream tier
    keys must include this (via MeshState.key) so invalidation is inherited."""
    return cache.tier_key(
        mesh_seed=config.mesh_seed,
        r=config.r,
        R=config.R,
        lloyd_max_iter=config.lloyd_max_iter,
        lloyd_tol=config.lloyd_tol,
        poisson_k=_POISSON_K,
    )


def build_mesh(config: MeshConfig) -> MeshState:
    """Build (or load from cache) the Tier A mesh for `config`.

    Cached to `_CACHE_DIR` keyed on mesh_key(config) (any change to a MeshConfig
    field or `_POISSON_K` invalidates and rebuilds). Lloyd's displacement log is
    intentionally not cached/returned here — see run_mesh_pipeline for that.
    """
    key = mesh_key(config)

    cached_result: MeshPipelineResult | None = None

    def builder() -> dict[str, np.ndarray]:
        nonlocal cached_result
        cached_result = run_mesh_pipeline(config)
        return {
            "points": cached_result.points,
            "n_ring": np.array([cached_result.n_ring]),
            "indptr": cached_result.csr_pattern[0],
            "indices": cached_result.csr_pattern[1],
            "w": cached_result.w,
            "A": cached_result.A,
            "interior_mask": cached_result.interior_mask,
        }

    data = cache.load_or_build(key, _CACHE_DIR, builder)
    points = data["points"]
    # Reuse the triangulation built above on a cache miss; only re-triangulate here
    # when load_or_build actually hit the cache (Delaunay isn't itself cacheable,
    # since it's not a plain ndarray -- see cache.load_or_build).
    tri = cached_result.delaunay if cached_result is not None else build_delaunay(points)

    return MeshState(
        config=config,
        key=key,
        points=points,
        n_ring=int(data["n_ring"][0]),
        delaunay=tri,
        csr_pattern=(data["indptr"], data["indices"]),
        w=data["w"],
        A=data["A"],
        interior_mask=data["interior_mask"],
    )
