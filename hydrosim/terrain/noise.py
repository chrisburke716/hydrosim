"""Hand-rolled vectorized gradient noise at arbitrary points (DECISIONS #6, build step 8).

Most noise libraries only evaluate on regular grids; the mesh is a scattered point set,
so this is classic 2D Perlin noise written directly over point arrays. Everything here
is pointwise: a point's value depends only on its own coordinates and the tables drawn
from the RNG, never on the other points evaluated with it (no mesh-dependent
normalisation), so terrain at a vertex doesn't shift when the mesh around it changes.
"""
from dataclasses import dataclass

import numpy as np

_TABLE_SIZE = 256
# Max |n| of 2D Perlin noise with unit gradients: sqrt(N / 4) for N = 2, attained at a
# cell centre when all four gradients point at it. Dividing by it maps n into [-1, 1].
_PERLIN_BOUND = np.sqrt(0.5)
# Wavelength ratio between octaves. Fixed rather than a TerrainConfig field: not in the
# DECISIONS #6 parameter list, and 2 is the standard choice.
LACUNARITY = 2.0


@dataclass(frozen=True)
class NoiseTable:
    """Lattice tables for gradient_noise.

    perm: (2 * 256,) int64, a permutation of 0..255 repeated twice so the nested
        lookup perm[perm[i] + j] (i, j in 0..255) never needs a wrap.
    grads: (256, 2) unit gradient vectors, indexed by the hashed lattice corner.
    """

    perm: np.ndarray
    grads: np.ndarray


@dataclass(frozen=True)
class OctaveTransform:
    """Per-octave lattice coordinates: rotate (x, y) by theta, scale by 1/wavelength,
    shift by offset (lattice units). Breaks lattice-axis alignment (which ridged noise
    would otherwise exaggerate into visible grid artefacts) and decorrelates octaves."""

    theta: float
    offset: tuple[float, float]


def make_table(rng: np.random.Generator) -> NoiseTable:
    """Draw a NoiseTable: the permutation, then 256 gradient angles uniform in
    [0, 2 pi). Random angles rather than Perlin's 8-12 fixed directions, for isotropy.
    Fixed draw order, so the same rng state always gives the same table."""
    perm = rng.permutation(_TABLE_SIZE).astype(np.int64)
    angles = rng.uniform(0.0, 2.0 * np.pi, _TABLE_SIZE)
    return NoiseTable(
        perm=np.concatenate([perm, perm]),
        grads=np.column_stack([np.cos(angles), np.sin(angles)]),
    )


def make_transforms(rng: np.random.Generator, n_octaves: int) -> list[OctaveTransform]:
    """One OctaveTransform per octave, drawn octave by octave (theta, then the
    offset), so octave k's transform doesn't depend on how many octaves follow."""
    out = []
    for _ in range(n_octaves):
        theta = rng.uniform(0.0, 2.0 * np.pi)
        ox, oy = rng.uniform(0.0, _TABLE_SIZE, 2)
        out.append(OctaveTransform(theta=float(theta), offset=(float(ox), float(oy))))
    return out


def _fade(t: np.ndarray) -> np.ndarray:
    """Perlin's quintic 6t^5 - 15t^4 + 10t^3: 0 -> 0, 1 -> 1, first and second
    derivatives zero at both ends (so the noise is C2 across cell boundaries)."""
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def gradient_noise(px: np.ndarray, py: np.ndarray, table: NoiseTable) -> np.ndarray:
    """2D Perlin gradient noise at lattice coordinates (px, py), in [-1, 1].

    Exactly 0 at integer lattice points; periodic with period 256 in both axes (an
    octave repeats every 256 wavelengths -- far beyond the domain at the defaults,
    but a tiny base_wavelength on a huge R would tile visibly).
    """
    x0, y0 = np.floor(px), np.floor(py)
    fx, fy = px - x0, py - y0
    i = x0.astype(np.int64) & (_TABLE_SIZE - 1)
    j = y0.astype(np.int64) & (_TABLE_SIZE - 1)
    i1, j1 = (i + 1) & (_TABLE_SIZE - 1), (j + 1) & (_TABLE_SIZE - 1)
    perm, grads = table.perm, table.grads

    def corner(ci, cj, dx, dy):
        g = grads[perm[perm[ci] + cj]]
        return g[..., 0] * dx + g[..., 1] * dy

    n00 = corner(i, j, fx, fy)
    n10 = corner(i1, j, fx - 1.0, fy)
    n01 = corner(i, j1, fx, fy - 1.0)
    n11 = corner(i1, j1, fx - 1.0, fy - 1.0)
    u, v = _fade(fx), _fade(fy)
    bottom = n00 + u * (n10 - n00)
    top = n01 + u * (n11 - n01)
    return (bottom + v * (top - bottom)) / _PERLIN_BOUND


def octave_noise(
    x: np.ndarray, y: np.ndarray, wavelength: float, tr: OctaveTransform, table: NoiseTable
) -> np.ndarray:
    """gradient_noise at physical (x, y) (m) for one octave of the given wavelength (m)."""
    c, s = np.cos(tr.theta), np.sin(tr.theta)
    px = (c * x - s * y) / wavelength + tr.offset[0]
    py = (s * x + c * y) / wavelength + tr.offset[1]
    return gradient_noise(px, py, table)


def fbm(
    x: np.ndarray,
    y: np.ndarray,
    table: NoiseTable,
    transforms: list[OctaveTransform],
    base_wavelength: float,
    persistence: float,
) -> np.ndarray:
    """Plain fBm: sum_k a_k n_k / sum_k a_k, a_k = persistence^k, wavelength
    base_wavelength / LACUNARITY^k, one octave per transform. In [-1, 1]."""
    total = np.zeros(np.shape(x))
    amp_sum = 0.0
    for k, tr in enumerate(transforms):
        a = persistence**k
        total += a * octave_noise(x, y, base_wavelength / LACUNARITY**k, tr, table)
        amp_sum += a
    return total / amp_sum


def ridged_fbm(
    x: np.ndarray,
    y: np.ndarray,
    table: NoiseTable,
    transforms: list[OctaveTransform],
    base_wavelength: float,
    persistence: float,
    ridge_weight: float,
) -> np.ndarray:
    """Ridged fBm (DECISIONS #6), in [0, 1].

    Per octave s_k = 1 - |n_k| (ridges on n's zero lines, valleys at its extrema),
    weighted by w_0 = 1, w_k = (1 - ridge_weight) + ridge_weight * s_{k-1}: with
    ridge_weight = 1 fine octaves are suppressed in valleys (s ~ 0) and kept on
    ridges, with 0 every octave counts fully. f = sum_k a_k w_k s_k / sum_k a_k,
    a_k = persistence^k; since s, w in [0, 1], f is too. The normalisation is the
    analytic bound, not the sampled max, to stay pointwise -- so the real peak of f
    sits somewhat below 1.
    """
    total = np.zeros(np.shape(x))
    amp_sum = 0.0
    s_prev = None
    for k, tr in enumerate(transforms):
        a = persistence**k
        s = 1.0 - np.abs(octave_noise(x, y, base_wavelength / LACUNARITY**k, tr, table))
        w = 1.0 if s_prev is None else (1.0 - ridge_weight) + ridge_weight * s_prev
        total += a * w * s
        amp_sum += a
        s_prev = s
    return total / amp_sum
