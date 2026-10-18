import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hydrosim import cache
from hydrosim.config import TerrainConfig
from hydrosim.mesh.state import MeshState
from hydrosim.terrain.generators import get_generator

# CWD-relative, like the Tier A cache (see CLAUDE.md "Mesh cache is CWD-relative").
_CACHE_DIR = Path("cache") / "terrain"
# Bump whenever generator or envelope *code* changes in a way that changes z for an
# unchanged TerrainConfig — the cache key can't see code, only config, so without a
# bump build_terrain would silently serve stale cached terrain (same bug class as
# Tier A's _POISSON_K).
_TERRAIN_CODE_VERSION = 1


@dataclass(frozen=True)
class TerrainState:
    """The single Tier B artifact (docs/HYDROSIM_PLAN.md #3).

    z: bed elevation (m) for every mesh vertex, ring included (index-aligned with
        MeshState.points) — Tier C needs the ring bed, not just the interior.
    config: the TerrainConfig this terrain was built from.
    key: Tier B cache key, which folds in the mesh's Tier A key (see terrain_key).
    """

    z: np.ndarray
    config: TerrainConfig
    key: str


def terrain_key(mesh: MeshState, config: TerrainConfig) -> str:
    """Tier B cache key: the inherited Tier A key, _TERRAIN_CODE_VERSION, and every
    TerrainConfig field, so any mesh, terrain-code or terrain-config change
    invalidates the cached terrain."""
    return cache.tier_key(
        mesh_key=mesh.key,
        terrain_code_version=_TERRAIN_CODE_VERSION,
        **dataclasses.asdict(config),
    )


def build_terrain(mesh: MeshState, config: TerrainConfig) -> TerrainState:
    """Evaluate `config.generator` at the mesh vertices (or load from cache).

    The terrain RNG is seeded from `config.terrain_seed` only, independent of the
    mesh RNG, so different terrains can be compared on identical geometry.
    """
    key = terrain_key(mesh, config)
    # Resolved before the cache lookup so a bad name fails fast, not only on a miss.
    generator = get_generator(config.generator)

    def builder() -> dict[str, np.ndarray]:
        rng = np.random.default_rng(config.terrain_seed)
        x, y = mesh.points[:, 0], mesh.points[:, 1]
        return {"z": generator(x, y, mesh.config.R, config, rng)}

    data = cache.load_or_build(key, _CACHE_DIR, builder)
    return TerrainState(z=data["z"], config=config, key=key)
