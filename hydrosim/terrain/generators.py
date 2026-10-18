"""Pluggable terrain generators: z = f(x, y) evaluated at arbitrary mesh points.

Generator contract: `generator(x, y, R, config, rng) -> z` with x, y, z in m, all
shape (N,). Must be a pure function of its arguments apart from drawing from `rng`
(the terrain RNG stream, independent of the mesh's), so Tier B caching is valid.
"""
from collections.abc import Callable

import numpy as np

from hydrosim.config import TerrainConfig
from hydrosim.terrain.envelope import apply_envelope, radial_fraction

Generator = Callable[
    [np.ndarray, np.ndarray, float, TerrainConfig, np.random.Generator], np.ndarray
]


def cone(
    x: np.ndarray,
    y: np.ndarray,
    R: float,
    config: TerrainConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Analytic radial cone (build step 2): land shape f = 1 - rho under the shared
    island envelope. Peak z = relief at the centre, z = -ring_depth for
    rho >= envelope_outer, monotone non-increasing in rho (no pits). Ignores `rng`.
    """
    rho = radial_fraction(x, y, R)
    return apply_envelope(
        1.0 - rho,
        rho,
        config.relief,
        config.ring_depth,
        config.envelope_inner,
        config.envelope_outer,
    )


GENERATORS: dict[str, Generator] = {"cone": cone}


def get_generator(name: str) -> Generator:
    """Look up a generator by TerrainConfig.generator name; ValueError if unknown."""
    try:
        return GENERATORS[name]
    except KeyError:
        raise ValueError(
            f"unknown terrain generator {name!r}; valid: {sorted(GENERATORS)}"
        ) from None
