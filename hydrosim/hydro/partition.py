"""Tier C: ocean flood-fill, Dirichlet mask, and the active-set index maps
(docs/HYDROSIM_DECISIONS.md #4).

Tier C masks the Tier A CSR pattern and never rebuilds it: everything here is a
boolean mask or index map aligned with MeshState.points / csr_pattern. Not persisted
to disk (it takes milliseconds); PartitionState still carries a key that inherits
the Tier B key, so Tier D and recording can key their runs on it.
"""
import dataclasses
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from hydrosim import cache
from hydrosim.config import PartitionConfig
from hydrosim.mesh.state import MeshState
from hydrosim.terrain.state import TerrainState, terrain_key

# Bump whenever partition *code* changes the masks for an unchanged config (e.g. the
# strict z < sea_level test, the active-edge rule). Nothing in Tier C is persisted,
# but Tier D and recording key their runs on partition_key, and the key can't see
# code -- same bug class as _TERRAIN_CODE_VERSION / Tier A's _POISSON_K.
_PARTITION_CODE_VERSION = 1


def ocean_mask(
    indptr: np.ndarray,
    indices: np.ndarray,
    z: np.ndarray,
    sea_level: float,
    seeds: np.ndarray,
) -> np.ndarray:
    """Vertices reachable from `seeds` through vertices with z < sea_level.

    `indptr`/`indices` is a symmetric vertex-adjacency CSR pattern (Tier A's
    csr_pattern). "Below sea level" is strict (DECISIONS #4): a vertex exactly at
    sea_level is dry land and blocks the fill. Seeds that are not themselves below
    sea level contribute nothing. Returns a bool mask of shape (N,).
    """
    n = len(indptr) - 1
    wet = z < sea_level
    adjacency = csr_matrix(
        (np.ones(len(indices), dtype=np.int8), indices, indptr), shape=(n, n)
    )
    # Restricting to the wet subgraph *before* labelling is what makes this a flood
    # fill: two wet vertices share a component only via a path of wet vertices.
    wet_idx = np.flatnonzero(wet)
    _, labels = connected_components(
        adjacency[wet_idx][:, wet_idx], directed=False
    )

    full_labels = np.full(n, -1)
    full_labels[wet_idx] = labels
    seed_labels = np.unique(full_labels[seeds])
    seed_labels = seed_labels[seed_labels >= 0]

    # Dry vertices keep label -1, which was filtered out of seed_labels above.
    return np.isin(full_labels, seed_labels)


def csr_rows(indptr: np.ndarray) -> np.ndarray:
    """Row index of every CSR entry, so entry e is the directed pair
    (rows[e], indices[e])."""
    return np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))


def active_edges(
    dirichlet: np.ndarray, rows: np.ndarray, indices: np.ndarray
) -> np.ndarray:
    """The Tier C active-edge rule (DECISIONS #4): an entry is active iff at least
    one endpoint is non-Dirichlet. Single source of truth, shared with Tier D."""
    active = ~dirichlet
    return active[rows] | active[indices]


@dataclass(frozen=True)
class PartitionState:
    """The single Tier C artifact (docs/HYDROSIM_PLAN.md #3).

    dirichlet: bool (N,), True on ring-connected ocean (ring included); eta is
        pinned at config.sea_level there. Endorheic basins are *not* Dirichlet.
    active_idx: int (n_active,), ascending full-mesh indices of the non-Dirichlet
        vertices: the compact index Tier D's state vectors (h, rain, ...) use.
    full_to_active: int (N,), inverse of active_idx; -1 on Dirichlet vertices.
    active_edge_mask: bool (nnz,), parallel to the Tier A csr_pattern `indices`;
        True for directed entries (i, j) with at least one active endpoint. Entries
        with both endpoints Dirichlet carry no flux that matters and drop out.
    config: the PartitionConfig this partition was built from.
    key: Tier C key, folding in the Tier B key (and through it Tier A's).

    Guaranteed: every active vertex has a finite Voronoi area A_i (it is in
    MeshState.interior_mask), and n_active >= 1.
    """

    dirichlet: np.ndarray
    active_idx: np.ndarray
    full_to_active: np.ndarray
    active_edge_mask: np.ndarray
    config: PartitionConfig
    key: str


def partition_key(terrain: TerrainState, config: PartitionConfig) -> str:
    """Tier C key: the inherited Tier B key, _PARTITION_CODE_VERSION, and every
    PartitionConfig field, so any mesh, terrain, partition-code or sea-level change
    gives a new key."""
    return cache.tier_key(
        terrain_key=terrain.key,
        partition_code_version=_PARTITION_CODE_VERSION,
        **dataclasses.asdict(config),
    )


def build_partition(
    mesh: MeshState, terrain: TerrainState, config: PartitionConfig
) -> PartitionState:
    """Flood-fill the ocean from the ring and build the active-set masks.

    Raises ValueError if `terrain` was not built on `mesh`, if any ring vertex is not
    below sea level (the ring must be wet, DECISIONS #4: a dry ring has K -> 0 and
    stops conducting), or if the whole domain floods (no active vertices left).
    """
    # Equal-N terrain from a different mesh would otherwise pass silently, giving a
    # mask built from one mesh's adjacency and another mesh's z.
    if terrain.key != terrain_key(mesh, terrain.config):
        raise ValueError("terrain was not built on this mesh (terrain key mismatch)")

    z = terrain.z
    n_ring = mesh.n_ring
    if not np.all(z[:n_ring] < config.sea_level):
        raise ValueError(
            f"ring must be wet: need sea_level ({config.sea_level}) above every ring "
            f"bed z (max {z[:n_ring].max()}; ring_depth={terrain.config.ring_depth})"
        )

    indptr, indices = mesh.csr_pattern
    dirichlet = ocean_mask(indptr, indices, z, config.sea_level, np.arange(n_ring))
    active = ~dirichlet
    active_idx = np.flatnonzero(active)
    if active_idx.size == 0:
        raise ValueError(
            f"sea_level {config.sea_level} floods the whole domain; no active vertices"
        )

    # Holds automatically: unbounded Voronoi cells belong to hull (= ring) vertices,
    # which are always Dirichlet once the wet-ring check above passes. Checked
    # anyway because Tier D divides by A_i and would silently produce NaN.
    if not mesh.interior_mask[active_idx].all():
        raise AssertionError("active vertex with an unbounded Voronoi cell (no A_i)")

    full_to_active = np.full(len(z), -1, dtype=np.int64)
    full_to_active[active_idx] = np.arange(active_idx.size)

    active_edge_mask = active_edges(dirichlet, csr_rows(indptr), indices)

    return PartitionState(
        dirichlet=dirichlet,
        active_idx=active_idx,
        full_to_active=full_to_active,
        active_edge_mask=active_edge_mask,
        config=config,
        key=partition_key(terrain, config),
    )
