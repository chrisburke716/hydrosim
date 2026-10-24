"""Closed forms for the steady-state criteria (build step 7)."""
import numpy as np
import pytest

from hydrosim.hydro.steady import (
    criterion_series,
    first_steady,
    mass_imbalance_window,
    max_dhdt_window,
    window_frames,
)

NAN = np.nan
# 30-minute frames -> a 2-frame (1 h) window.
SCALARS = {
    "t": np.array([0.0, 1800.0, 3600.0, 5400.0, 7200.0]),
    "cum_in": np.array([0.0, 10.0, 20.0, 30.0, 40.0]),
    "cum_out": np.array([0.0, 0.0, 5.0, 15.0, 25.0]),
    "max_dhdt": np.array([NAN, 4.0, 1.0, 3.0, 2.0]),
    "dq_rel_window": np.array([NAN, NAN, 0.5, 0.2, 1e-4]),
}


def test_window_frames():
    assert window_frames(600.0) == 6
    assert window_frames(1800.0) == 2
    assert window_frames(7200.0) == 1  # never 0


def test_mass_imbalance_window_closed_form():
    """w = 2: k=2: |20 - 5| / 20; k=3: |20 - 15| / 20; k=4: |20 - 20| / 20."""
    got = mass_imbalance_window(SCALARS["cum_in"], SCALARS["cum_out"], 2)
    np.testing.assert_array_equal(got, [NAN, NAN, 0.75, 0.25, 0.0])


def test_mass_imbalance_nan_without_rain():
    got = mass_imbalance_window(np.zeros(4), np.zeros(4), 1)
    assert np.all(np.isnan(got))


def test_max_dhdt_window_closed_form():
    """w = 2, rain 2: k=2: max(4, 1) / 2; k=3: max(1, 3) / 2; k=4: max(3, 2) / 2."""
    got = max_dhdt_window(SCALARS["max_dhdt"], 2, 2.0)
    np.testing.assert_array_equal(got, [NAN, NAN, 2.0, 1.5, 1.5])


def test_first_steady_on_either_side_of_tol():
    """dq [., ., 0.5, 0.2, 1e-4]; mass [., ., 0.75, 0.25, 0]; dhdt [., ., 2, 1.5, 1.5]."""
    assert first_steady(SCALARS, 1800.0, 2.0, "dq", tol=1e-3) == 4
    assert first_steady(SCALARS, 1800.0, 2.0, "dq", tol=0.3) == 3
    assert first_steady(SCALARS, 1800.0, 2.0, "dq", tol=1e-5) is None
    assert first_steady(SCALARS, 1800.0, 2.0, "mass", tol=1e-3) == 4  # exactly balanced
    assert first_steady(SCALARS, 1800.0, 2.0, "dhdt", tol=1.0) is None
    early = {k: v[:2] for k, v in SCALARS.items()}
    assert first_steady(early, 1800.0, 2.0, "mass", tol=1.0) is None  # NaN: window not full


def test_unknown_criterion_rejected():
    with pytest.raises(ValueError):
        criterion_series(SCALARS, 1800.0, 2.0, "bogus")
