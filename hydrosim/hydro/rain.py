"""Rain forcing (docs/HYDROSIM_DECISIONS.md #5).

Separable interface: rain_i(t) = R0 * p_i * g(t), with p normalised so that
sum_i A_i p_i / sum_i A_i = 1 over active vertices (R0 is always the domain-mean
rate). v1 implements uniform p only; g is a linear onset ramp then constant
(pulse decay and piecewise-linear g are deferred).
"""
import numpy as np

_MM_PER_HR_TO_M_PER_S = 1e-3 / 3600.0


def mm_per_hr_to_m_per_s(rate_mm_hr: float) -> float:
    """Unit conversion at the config boundary: mm/hr -> m/s."""
    return rate_mm_hr * _MM_PER_HR_TO_M_PER_S


class Rain:
    """Base rain forcing. Call prepare() once per parameter set (with active-vertex
    arrays), then rate(t) every substep.

    R0_mm_hr: domain-mean rate after onset. ramp_s: onset ramp length t_ramp (s),
    g(t) = min(1, t / t_ramp); 0 means a sharp onset (g = 1 from t = 0).
    """

    def __init__(self, R0_mm_hr: float, ramp_s: float = 0.0) -> None:
        if ramp_s < 0.0:
            raise ValueError(f"ramp_s must be >= 0, got {ramp_s}")
        self.R0 = mm_per_hr_to_m_per_s(R0_mm_hr)
        self.ramp_s = ramp_s
        self.p: np.ndarray | None = None

    def prepare(
        self, x: np.ndarray, y: np.ndarray, z: np.ndarray, A: np.ndarray
    ) -> None:
        """Build the spatial pattern self.p over active vertices (all args shape
        (n_active,)). Subclasses must keep sum(A p) / sum(A) = 1."""
        raise NotImplementedError

    def g(self, t: float) -> float:
        """Temporal shape g(t), dimensionless: linear onset ramp, then 1."""
        if self.ramp_s == 0.0:
            return 1.0
        return min(1.0, t / self.ramp_s)

    def dt_cap(self, t: float) -> float:
        """Upper bound on dt (s) the forcing imposes at time t: t_ramp / 10 during
        the onset ramp (DECISIONS #3, so the ramp is resolved by >= 10 substeps),
        inf otherwise. Subclasses with other time structure override this."""
        if self.ramp_s > 0.0 and t < self.ramp_s:
            return self.ramp_s / 10.0
        return np.inf

    def rate(self, t: float) -> np.ndarray:
        """Rain rate (m/s) per active vertex at time t (s), shape (n_active,)."""
        if self.p is None:
            raise RuntimeError("Rain.prepare() must be called before rate()")
        return self.R0 * self.g(t) * self.p


class UniformRain(Rain):
    """Spatially uniform rain: p = 1 everywhere (trivially normalised)."""

    def prepare(
        self, x: np.ndarray, y: np.ndarray, z: np.ndarray, A: np.ndarray
    ) -> None:
        self.p = np.ones_like(A, dtype=float)
