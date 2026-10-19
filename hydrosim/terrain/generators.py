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


# cone_pit geometry, in units of R / of relief. Fixed rather than TerrainConfig
# fields: cone_pit is a QA/test fixture, and fields would add pit-only knobs to every
# generator's Tier B key. Chosen so the pit bottom sits at f = 0.7 - 0.9 = -0.2
# (z = -0.2 * relief, below default sea level) while its centre is 5 sigma from the
# domain centre and ~8 sigma from the default coast (rho ~ 0.79), so the sub-sea-level
# region is a closed depression on dry land. (With the default envelope the rim toward
# the coast peaks near z ~ 0.51 * relief, so the pit stays closed up to that sea level.) Changing these changes cone_pit's z for an
# unchanged config: bump _TERRAIN_CODE_VERSION in terrain/state.py if you do.
_PIT_RHO = 0.3
_PIT_SIGMA = 0.06
_PIT_DEPTH = 0.9


def cone_pit(
    x: np.ndarray,
    y: np.ndarray,
    R: float,
    config: TerrainConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """The cone with one smooth Gaussian pit on the +x axis (build step 3): an
    endorheic basin, below sea level at the defaults but cut off from the ring, for
    exercising Tier C (it must stay active) and later lake filling.

    f = (1 - rho) - _PIT_DEPTH * exp(-d^2 / (2 _PIT_SIGMA^2)), d = distance from
    (_PIT_RHO * R, 0) in units of R, then the shared envelope. The pit lives in f,
    before the envelope, so the collar is still exactly -ring_depth. Ignores `rng`.
    """
    rho = radial_fraction(x, y, R)
    d2 = ((x / R - _PIT_RHO) ** 2) + (y / R) ** 2
    f = (1.0 - rho) - _PIT_DEPTH * np.exp(-d2 / (2.0 * _PIT_SIGMA**2))
    return apply_envelope(
        f,
        rho,
        config.relief,
        config.ring_depth,
        config.envelope_inner,
        config.envelope_outer,
    )


GENERATORS: dict[str, Generator] = {"cone": cone, "cone_pit": cone_pit}


def get_generator(name: str) -> Generator:
    """Look up a generator by TerrainConfig.generator name; ValueError if unknown."""
    try:
        return GENERATORS[name]
    except KeyError:
        raise ValueError(
            f"unknown terrain generator {name!r}; valid: {sorted(GENERATORS)}"
        ) from None
