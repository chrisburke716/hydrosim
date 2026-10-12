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
