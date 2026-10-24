"""Steady-state criteria over recorded frame scalars (DECISIONS #8, build step 7).

Pure functions of the per-frame series a run already records (RunResult fields or
Recording.scalars -- both carry the same names), so no criterion needs a stored
column of its own. Every criterion is a dimensionless relative change over a
window of w = window_frames(frame_interval) frames (~DQ_WINDOW_S, #8's ~1 h), and
is NaN until the window is full:

    "mass": |dI - dO| / dI, dI and dO the rain in / outflow over the window
            (candidate 2, global balance). Blind to small regions; on a closed
            basin it stays at the basin's capture fraction until it spills.
    "dhdt": max of Frame.max_dhdt over the window / the rain rate (candidate 1):
            the largest fraction of rainfall still going into storage anywhere.
    "dq":   Frame.dq_rel_window (candidate 3, discharge-field change), recorded.

Apply only under constant forcing (#8): with rain still ramping, every criterion
can read "unsteady" for reasons that aren't the flow.
"""
import numpy as np

from hydrosim.hydro.stepper import DQ_WINDOW_S

CRITERIA = ("mass", "dhdt", "dq")
# Chosen in build step 7 (DECISIONS #8, .claude/notes/step-7-qa.md): mass < 1e-3 hit
# the outlet-settled time in every open-basin run and was never premature, and it
# never fires on a still-filling closed basin. dq fired up to 133 h early on a filling
# lake and spikes as lake edges flood new cells; dhdt was never early but hours late.
DEFAULT_CRITERION = "mass"
DEFAULT_TOL = 1e-3


def window_frames(frame_interval: float) -> int:
    """Frames per steady-state window: round(DQ_WINDOW_S / frame_interval), >= 1
    (the same window Simulation uses for dq_rel_window)."""
    return max(1, round(DQ_WINDOW_S / frame_interval))


def mass_imbalance_window(cum_in: np.ndarray, cum_out: np.ndarray, w: int) -> np.ndarray:
    """|(I_k - I_{k-w}) - (O_k - O_{k-w})| / (I_k - I_{k-w}) per frame k; NaN for
    k < w or where no rain fell over the window."""
    out = np.full(len(cum_in), np.nan)
    d_in = cum_in[w:] - cum_in[:-w]
    d_out = cum_out[w:] - cum_out[:-w]
    with np.errstate(divide="ignore", invalid="ignore"):
        out[w:] = np.where(d_in > 0.0, np.abs(d_in - d_out) / d_in, np.nan)
    return out


def max_dhdt_window(max_dhdt: np.ndarray, w: int, rain_m_s: float) -> np.ndarray:
    """max(max_dhdt[k-w+1 .. k]) / rain_m_s per frame k; NaN for k < w (frame 0's
    max_dhdt is NaN and is never inside a full window)."""
    out = np.full(len(max_dhdt), np.nan)
    if len(max_dhdt) > w:
        windows = np.lib.stride_tricks.sliding_window_view(max_dhdt[1:], w)
        out[w:] = windows.max(axis=1) / rain_m_s
    return out


def criterion_series(scalars, frame_interval: float, rain_m_s: float, name: str) -> np.ndarray:
    """The named criterion per frame. `scalars`: anything with t, cum_in, cum_out,
    max_dhdt, dq_rel_window as attributes or mapping keys (RunResult,
    Recording.scalars)."""
    get = scalars.__getitem__ if isinstance(scalars, dict) else lambda n: getattr(scalars, n)
    w = window_frames(frame_interval)
    if name == "mass":
        return mass_imbalance_window(get("cum_in"), get("cum_out"), w)
    if name == "dhdt":
        return max_dhdt_window(get("max_dhdt"), w, rain_m_s)
    if name == "dq":
        return np.asarray(get("dq_rel_window"))
    raise ValueError(f"unknown criterion {name!r}; valid: {CRITERIA}")


def first_steady(
    scalars,
    frame_interval: float,
    rain_m_s: float,
    criterion: str = DEFAULT_CRITERION,
    tol: float = DEFAULT_TOL,
) -> int | None:
    """First frame whose criterion value is below tol, or None (NaN never counts).
    The first crossing, not "stays below": that is what a run stopping as soon as
    it reads steady would do."""
    hits = np.flatnonzero(criterion_series(scalars, frame_interval, rain_m_s, criterion) < tol)
    return int(hits[0]) if len(hits) else None
