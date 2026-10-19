from dataclasses import dataclass


@dataclass(frozen=True)
class MeshConfig:
    """Tier A (mesh) parameters. Every field is part of the cache key in
    hydrosim.mesh.state.build_mesh — changing any value invalidates the cached mesh.

    mesh_seed: RNG seed for the Bridson sampling, independent of the terrain RNG.
    r: target point spacing (m), i.e. the Poisson-disk minimum distance.
    R: disc radius (m) of the full mesh domain.
    lloyd_max_iter: cap on Lloyd relaxation iterations, in case tol is never reached.
    lloyd_tol: Lloyd convergence threshold, as a fraction of r (mean vertex
        displacement below tol * r stops relaxation).
    """

    mesh_seed: int
    r: float
    R: float
    lloyd_max_iter: int = 200
    lloyd_tol: float = 0.01


@dataclass(frozen=True)
class TerrainConfig:
    """Tier B (terrain) parameters. Every field is part of the Tier B cache key in
    hydrosim.terrain.state.build_terrain, together with the inherited Tier A key.

    Fields are generator-agnostic Tier B parameters (docs/HYDROSIM_DECISIONS.md #6);
    generator-specific knobs (noise wavelength, octaves, ...) get added alongside
    when the generator that needs them lands (build step 8).

    generator: key into hydrosim.terrain.generators.GENERATORS.
    terrain_seed: RNG seed for the terrain stream, independent of mesh_seed.
        Deterministic generators (e.g. "cone") ignore it.
    relief: peak land height (m), reached at the domain centre by "cone".
    ring_depth: depth (m) of the ocean floor beyond envelope_outer; the ring bed sits
        at z = -ring_depth. Must be positive so the ring is wet (DECISIONS #4).
    envelope_inner, envelope_outer: radial fractions of R over which the island
        envelope tapers from land (1) to ocean floor (0). 0 < inner < outer <= 1.
    """

    generator: str = "cone"
    terrain_seed: int = 0
    relief: float = 1000.0
    ring_depth: float = 150.0
    envelope_inner: float = 0.6
    envelope_outer: float = 0.95

    def __post_init__(self) -> None:
        # Enforced here rather than left to the generator: a dry ring (ring_depth <= 0)
        # or an envelope extending past the ring (outer > 1) would build without error
        # but silently break Tier C's wet-ring / flat-collar assumptions.
        if self.ring_depth <= 0.0:
            raise ValueError(f"ring_depth must be > 0, got {self.ring_depth}")
        if not 0.0 < self.envelope_inner < self.envelope_outer <= 1.0:
            raise ValueError(
                "need 0 < envelope_inner < envelope_outer <= 1, got "
                f"{self.envelope_inner}, {self.envelope_outer}"
            )


@dataclass(frozen=True)
class PartitionConfig:
    """Tier C (partition) parameters. Every field is part of the Tier C key in
    hydrosim.hydro.partition.build_partition, together with the inherited Tier B key.

    sea_level: free-surface elevation (m) the ocean is pinned at. Vertices with
        z < sea_level that connect to the ring become Dirichlet (DECISIONS #4).
        Not validated here: the constraints that matter (ring wet, island non-empty)
        depend on the terrain, so build_partition checks them.
    """

    sea_level: float = 0.0
