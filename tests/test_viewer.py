"""Closed-form check of the viewer's per-frame depth -> (eta, opacity) mapping
(hydrosim.viz.viewer.water_arrays); the interactive window itself is manual QA."""
import numpy as np

from hydrosim.viz.viewer import water_arrays


def test_water_arrays_closed_form():
    """Vertices: dry, h = 1e-2 m, h = 2 m, ocean (z = -4, sea level 0.5).
    Ramp 1 mm .. 1 m in log10 (explicit, not the H_LO default): alpha(1e-2) = (-2 + 3) / (0 + 3) = 1/3,
    alpha(2) clips to 1, dry is 0 (log10 0 = -inf), and the ocean is forced
    opaque with eta exactly sea level and h = sea_level - z = 4.5."""
    z = np.array([10.0, 5.0, -1.0, -4.0])
    dirichlet = np.array([False, False, False, True])
    eta, alpha, log_h = water_arrays(
        z, np.array([0.0, 1e-2, 2.0], dtype=np.float32), np.array([0, 1, 2]), dirichlet, 0.5,
        h_lo=1e-3, h_hi=1.0,
    )
    np.testing.assert_allclose(alpha, [0.0, 1 / 3, 1.0, 1.0], rtol=1e-6)
    np.testing.assert_allclose(eta, [10.0, 5.01, 1.0, 0.5], rtol=1e-6)
    assert eta[3] == 0.5
    assert log_h[0] == -np.inf and log_h[3] == np.log10(4.5)
