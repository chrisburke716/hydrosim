"""Pluggable terrain generators: z = f(x, y) evaluated at arbitrary mesh points.

Generator contract: `generator(x, y, R, config, rng) -> z` with x, y, z in m, all
shape (N,). Must be a pure function of its arguments apart from drawing from `rng`
(the terrain RNG stream, independent of the mesh's), so Tier B caching is valid.
"""
from collections.abc import Callable

import numpy as np

from hydrosim.config import TerrainConfig
from hydrosim.terrain import noise
from hydrosim.terrain.envelope import apply_envelope, radial_fraction, smoothstep_down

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
    return _dented_cone(x, y, R, config, _PIT_RHO, _PIT_SIGMA, _PIT_DEPTH)


def _dented_cone(
    x: np.ndarray, y: np.ndarray, R: float, config: TerrainConfig,
    centre_rho: float, sigma: float, depth: float,
) -> np.ndarray:
    """f = (1 - rho) - depth * exp(-d^2 / (2 sigma^2)), d the distance from
    (centre_rho * R, 0) in units of R, under the shared envelope."""
    rho = radial_fraction(x, y, R)
    d2 = ((x / R - centre_rho) ** 2) + (y / R) ** 2
    f = (1.0 - rho) - depth * np.exp(-d2 / (2.0 * sigma**2))
    return apply_envelope(
        f,
        rho,
        config.relief,
        config.ring_depth,
        config.envelope_inner,
        config.envelope_outer,
    )


# cone_lake geometry (build step 7), units as for cone_pit. A Gaussian dent closes a
# depression on the unit cone slope only once depth > sigma sqrt(e) ~ 1.65 sigma
# (its steepest flank must out-slope the cone); 0.228 = 1.9 sigma, just past that,
# gives a shallow, wide basin well above sea level. At R = 25 km, r = 300 m, default
# relief: ~8 m deep at its spill point, ~28 cells (~2.5 km across), catching ~10% of
# the island, so at 10 mm/hr it fills in ~12 h, then spills and carries throughflow
# -- a lake where K_max sets the surface tilt, unlike cone_pit's (~a simulated year
# to fill). Same _TERRAIN_CODE_VERSION rule as cone_pit.
_LAKE_RHO = 0.45
_LAKE_SIGMA = 0.12
_LAKE_DEPTH = 0.228


def cone_lake(
    x: np.ndarray,
    y: np.ndarray,
    R: float,
    config: TerrainConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """The cone with one shallow, wide Gaussian dent on the +x axis (build step 7):
    a closed basin above sea level that fills and spills within a simulated day, for
    the K_max sweep and steady-state criteria. Same form as cone_pit with the
    _LAKE_* constants. Ignores `rng`."""
    return _dented_cone(x, y, R, config, _LAKE_RHO, _LAKE_SIGMA, _LAKE_DEPTH)


# Coast-warp noise (build step 8): wavelength in units of R and octave count. Fixed
# constants, not TerrainConfig fields (DECISIONS #6 lists only the warp amplitude):
# ~0.4 R gives a few headlands and bays around the island. Changing either changes
# ridged's z for an unchanged config: bump _TERRAIN_CODE_VERSION.
_COAST_WAVELENGTH_R = 0.4
_COAST_OCTAVES = 2


def ridged(
    x: np.ndarray,
    y: np.ndarray,
    R: float,
    config: TerrainConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Ridged fBm x dome x warped envelope (build step 8; DECISIONS #6).

    f = (1 - dome) * noise.ridged_fbm(...) + dome * (1 - rho), then
    z = apply_envelope(f, rho', ...) with the coast-warped radius
    rho' = rho + coast_warp * n_c * tau(rho): n_c a _COAST_OCTAVES fBm at
    _COAST_WAVELENGTH_R * R, tau = smoothstep_down(rho, envelope_outer, 1) so the
    warp vanishes at the ring and the ring bed stays exactly -ring_depth. (The band
    between envelope_outer and the ring is not flat: there tau < 1 still lets the
    warp pull rho' inside the envelope, so it slopes down to -ring_depth;
    MAX_COAST_WARP keeps it below sea level.)

    `rng` is split with spawn into independent ridged and coast streams, so e.g. a
    different octave count doesn't reshuffle the coastline. Pointwise in (x, y).
    """
    ridge_rng, coast_rng = rng.spawn(2)
    table = noise.make_table(ridge_rng)
    transforms = noise.make_transforms(ridge_rng, config.octaves)
    rho = radial_fraction(x, y, R)
    f_ridge = noise.ridged_fbm(
        x, y, table, transforms, config.base_wavelength, config.persistence,
        config.ridge_weight,
    )
    f = (1.0 - config.dome) * f_ridge + config.dome * (1.0 - rho)

    rho_env = rho
    if config.coast_warp > 0.0:  # config guarantees envelope_outer < 1 here
        coast_table = noise.make_table(coast_rng)
        coast_tr = noise.make_transforms(coast_rng, _COAST_OCTAVES)
        n_c = noise.fbm(x, y, coast_table, coast_tr, _COAST_WAVELENGTH_R * R, 0.5)
        tau = smoothstep_down(rho, config.envelope_outer, 1.0)
        rho_env = rho + config.coast_warp * n_c * tau
    return apply_envelope(
        f,
        rho_env,
        config.relief,
        config.ring_depth,
        config.envelope_inner,
        config.envelope_outer,
    )


GENERATORS: dict[str, Generator] = {
    "cone": cone, "cone_pit": cone_pit, "cone_lake": cone_lake, "ridged": ridged,
}


def get_generator(name: str) -> Generator:
    """Look up a generator by TerrainConfig.generator name; ValueError if unknown."""
    try:
        return GENERATORS[name]
    except KeyError:
        raise ValueError(
            f"unknown terrain generator {name!r}; valid: {sorted(GENERATORS)}"
        ) from None
