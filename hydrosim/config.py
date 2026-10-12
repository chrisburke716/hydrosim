from dataclasses import dataclass


@dataclass(frozen=True)
class MeshConfig:
    mesh_seed: int
    r: float
    R: float
    lloyd_max_iter: int = 200
    lloyd_tol: float = 0.01
