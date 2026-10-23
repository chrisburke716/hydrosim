"""Closed-form checks for Manning K (hydrosim.hydro.conductance), on one edge
0 - 1 of length d = 10 m, entries (0, 1) and (1, 0). Expected values are worked by
hand from K = h^(5/3) / (n sqrt(S)) and v = h^(2/3) sqrt(S) / n."""
import numpy as np
import pytest

from hydrosim.config import HydroConfig
from hydrosim.hydro.conductance import apply_floor, edge_conductance

ROWS = np.array([0, 1])
COLS = np.array([1, 0])
D = np.array([10.0, 10.0])
MASK = np.array([True, True])
NONE = HydroConfig(floor_mode="none")  # n = 0.035, K_max = 5000


def _flow(z, h, config=NONE, mask=MASK):
    z, h = np.asarray(z, float), np.asarray(h, float)
    return edge_conductance(z + h, h, ROWS, COLS, D, mask, config)


def test_manning_uncapped():
    """Donor h = 1 m, eta = [1.1, 1.0] so S = 0.1 / 10 = 0.01: K = 1 / (0.035 * 0.1)
    = 285.714... m^2/s and v = 1 * 0.1 / 0.035 = 2.857... m/s, identical in both
    directions."""
    flow = _flow([0.1, 1.0], [1.0, 0.0])
    np.testing.assert_allclose(flow.K, [1 / 0.0035] * 2, rtol=1e-12)
    np.testing.assert_allclose(flow.v, [0.1 / 0.035] * 2, rtol=1e-12)
    assert flow.K[0] == flow.K[1]


def test_upwind_depth_is_the_donors():
    """Receiver depth is irrelevant (a deeper receiver below doesn't raise K), and a
    dry donor above a wet receiver doesn't conduct at all."""
    deep_receiver = _flow([0.1, -4.0], [1.0, 5.0])  # eta = [1.1, 1.0], donor h = 1
    np.testing.assert_allclose(deep_receiver.K, [1 / 0.0035] * 2, rtol=1e-12)

    dry_donor = _flow([1.1, 0.0], [0.0, 1.0])  # eta = [1.1, 1.0], donor dry
    np.testing.assert_array_equal(dry_donor.K, 0.0)
    np.testing.assert_array_equal(dry_donor.v, 0.0)


def test_cap():
    """h = 10 m, S = 1e-4: 10^(5/3) / (0.035 * 0.01) ~ 1.3e5 > K_max -> K_max exactly.
    v stays the *uncapped* Manning velocity 10^(2/3) * 0.01 / 0.035 = 1.3262 m/s
    (not K_max S / h = 0.05 m/s)."""
    flow = _flow([0.0, 9.999], [10.0, 0.0])
    np.testing.assert_array_equal(flow.K, [5000.0, 5000.0])
    np.testing.assert_allclose(flow.v, [10 ** (2 / 3) * 0.01 / 0.035] * 2, rtol=1e-9)


def test_tie_is_symmetric_at_cap():
    """Equal eta, one end wet: S = 0 so K saturates the cap in *both* directions
    (step 4's row-endpoint tie rule gave K on one entry and 0 on the other); no
    slope, so no velocity."""
    flow = _flow([0.0, 2.0], [2.0, 0.0])  # eta = [2, 2]
    np.testing.assert_array_equal(flow.K, [5000.0, 5000.0])
    np.testing.assert_array_equal(flow.v, [0.0, 0.0])


def test_off_mask_entries_do_not_conduct():
    flow = _flow([0.1, 1.0], [1.0, 0.0], mask=np.array([False, False]))
    np.testing.assert_array_equal(flow.K, 0.0)
    np.testing.assert_array_equal(flow.v, 0.0)


def test_apply_floor_closed_form():
    """h_min = 1 mm. ramp: smoothstep(0.5) = 0.25 * 2 = 0.5, so 5e-4 -> 2.5e-4;
    smoothstep(0.1) = 0.01 * 2.8 = 0.028, so 1e-4 -> 2.8e-6; >= h_min unchanged.
    hard: zero up to h_min (inclusive), unchanged above. none: identity."""
    h = np.array([0.0, 1e-4, 5e-4, 1e-3, 2e-3])
    np.testing.assert_allclose(
        apply_floor(h, 1e-3, "ramp"), [0.0, 2.8e-6, 2.5e-4, 1e-3, 2e-3], rtol=1e-12
    )
    np.testing.assert_array_equal(apply_floor(h, 1e-3, "hard"), [0.0, 0.0, 0.0, 0.0, 2e-3])
    np.testing.assert_array_equal(apply_floor(h, 1e-3, "none"), h)
    with pytest.raises(ValueError):
        apply_floor(h, 1e-3, "soft")


def test_floor_applies_before_manning_power():
    """Ramp floor, donor h = 5e-4 -> h_f = 2.5e-4, S = 0.01:
    K = (2.5e-4)^(5/3) / (0.035 * 0.1) and v = (2.5e-4)^(2/3) * 0.1 / 0.035.
    Hard floor at the same depth: no conduction."""
    z, h = [0.6 - 5e-4, 0.5], [5e-4, 0.0]  # eta = [0.6, 0.5] (to roundoff)
    ramp = _flow(z, h, HydroConfig(floor_mode="ramp", h_min=1e-3))
    np.testing.assert_allclose(ramp.K, [2.5e-4 ** (5 / 3) / 0.0035] * 2, rtol=1e-9)
    np.testing.assert_allclose(ramp.v, [2.5e-4 ** (2 / 3) * 0.1 / 0.035] * 2, rtol=1e-9)

    hard = _flow(z, h, HydroConfig(floor_mode="hard", h_min=1e-3))
    np.testing.assert_array_equal(hard.K, 0.0)
