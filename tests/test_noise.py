"""Gradient noise and ridged fBm (build step 8): closed forms + contracts."""
import numpy as np
import pytest

from hydrosim.terrain import noise
from hydrosim.terrain.noise import NoiseTable, OctaveTransform, gradient_noise, make_table


def hand_table() -> NoiseTable:
    """perm = identity, so corner (i, j) hashes to gradient (i + j) mod 256:
    (0,0) -> g0 = (1, 0), (1,0) and (0,1) -> g1 = (0, 1), (1,1) -> g2 = (-1, 0)."""
    perm = np.arange(256, dtype=np.int64)
    grads = np.zeros((256, 2))
    grads[0], grads[1], grads[2] = (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)
    return NoiseTable(perm=np.concatenate([perm, perm]), grads=grads)


def test_gradient_noise_closed_form():
    """At the cell centre (0.5, 0.5) the corner dots are g0.(.5,.5) = .5,
    g1.(-.5,.5) = .5, g1.(.5,-.5) = -.5, g2.(-.5,-.5) = .5 and fade(.5) = .5:
    bottom .5, top 0 -> raw .25, / sqrt(1/2) -> .25 sqrt 2.
    At (0.25, 0) (cell edge, v = 0): g0.(.25,0) = .25, g1.(-.75,0) = 0,
    fade(.25) = 53/512 -> raw .25 (1 - 53/512)."""
    t = hand_table()
    got = gradient_noise(np.array([0.5, 0.25]), np.array([0.5, 0.0]), t)
    np.testing.assert_allclose(got, [0.25 * np.sqrt(2.0), 0.25 * (1 - 53 / 512) * np.sqrt(2.0)])


def test_gradient_noise_zero_on_lattice():
    t = make_table(np.random.default_rng(3))
    i, j = np.meshgrid(np.arange(-5, 300, 7.0), np.arange(-3, 260, 11.0))
    np.testing.assert_array_equal(gradient_noise(i.ravel(), j.ravel(), t), 0.0)


def test_gradient_noise_bounded_and_continuous():
    t = make_table(np.random.default_rng(4))
    rng = np.random.default_rng(5)
    px, py = rng.uniform(-50, 50, 200_000), rng.uniform(-50, 50, 200_000)
    assert np.abs(gradient_noise(px, py, t)).max() <= 1.0 + 1e-12
    # Across cell boundaries x = k and y = k (C0; the fade makes it C2).
    k = np.arange(-10, 10, dtype=float)
    y = rng.uniform(-10, 10, len(k))
    np.testing.assert_allclose(
        gradient_noise(k - 1e-9, y, t), gradient_noise(k + 1e-9, y, t), atol=1e-8
    )
    np.testing.assert_allclose(
        gradient_noise(y, k - 1e-9, t), gradient_noise(y, k + 1e-9, t), atol=1e-8
    )


def test_make_table_deterministic_per_seed():
    a, b = make_table(np.random.default_rng(7)), make_table(np.random.default_rng(7))
    np.testing.assert_array_equal(a.perm, b.perm)
    np.testing.assert_array_equal(a.grads, b.grads)
    c = make_table(np.random.default_rng(8))
    assert not np.array_equal(a.grads, c.grads)
    np.testing.assert_allclose(np.hypot(*a.grads.T), 1.0)


def stub_octaves(monkeypatch, values: dict[float, float]):
    """Make octave_noise return a constant per wavelength."""
    monkeypatch.setattr(
        noise, "octave_noise", lambda x, y, wl, tr, table: np.full(np.shape(x), values[wl])
    )


TR = [OctaveTransform(0.0, (0.0, 0.0))] * 2


@pytest.mark.parametrize(
    "ridge_weight, expected",
    # n = (0.6, -0.5) at wavelengths (1000, 500): s = (0.4, 0.5), a = (1, 0.5).
    # rw = 0: w1 = 1 -> (0.4 + 0.5 * 0.5) / 1.5. rw = 1: w1 = s0 = 0.4 ->
    # (0.4 + 0.5 * 0.4 * 0.5) / 1.5.
    [(0.0, 0.65 / 1.5), (1.0, 0.5 / 1.5), (0.5, (0.4 + 0.5 * 0.7 * 0.5) / 1.5)],
)
def test_ridged_fbm_closed_form(monkeypatch, ridge_weight, expected):
    stub_octaves(monkeypatch, {1000.0: 0.6, 500.0: -0.5})
    got = noise.ridged_fbm(np.zeros(3), np.zeros(3), None, TR, 1000.0, 0.5, ridge_weight)
    np.testing.assert_allclose(got, expected)


def test_fbm_closed_form(monkeypatch):
    """(0.6 + 0.5 * -0.5) / 1.5."""
    stub_octaves(monkeypatch, {1000.0: 0.6, 500.0: -0.5})
    got = noise.fbm(np.zeros(2), np.zeros(2), None, TR, 1000.0, 0.5)
    np.testing.assert_allclose(got, 0.35 / 1.5)


def test_octave_noise_rotation_and_offset():
    """A 90 degree rotation maps (x, y) -> (-y, x); then / wavelength + offset."""
    t = make_table(np.random.default_rng(9))
    tr = OctaveTransform(np.pi / 2, (3.0, 5.0))
    x, y = np.array([200.0, -50.0]), np.array([100.0, 30.0])
    np.testing.assert_allclose(
        noise.octave_noise(x, y, 100.0, tr, t),
        gradient_noise(-y / 100.0 + 3.0, x / 100.0 + 5.0, t),
        atol=1e-12,
    )
