#!/usr/bin/env python3
"""Compare the steady-state criteria on recorded runs (build step 7, DECISIONS #8).

For each run directory given: every criterion in hydrosim.hydro.steady, the time it
first drops below each --tols value (what --until-steady would stop on), and a
"truth" time -- the first frame from which the ~1 h windowed Q_out stays within
--truth-rel of its final value. Truth needs a run that actually ended steady (final
windowed Q_out within 1% of Q_in); otherwise (a closed basin still filling) it is
n/a. A second, field-level truth ("h truth") is the first frame from which
||h_k - h_final||_2 / ||h_final||_2 stays <= --truth-rel, from the recorded depth
frames (independent of the outlet: the mass criterion and the Q_out truth are nearly
the same quantity). A crossing before the later of the two truths is flagged as
premature (*). --plot draws one panel per run.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hydrosim.hydro import steady
from hydrosim.hydro.rain import mm_per_hr_to_m_per_s
from hydrosim.record import Recording


def windowed_rate(cum: np.ndarray, t: np.ndarray, w: int) -> np.ndarray:
    """(cum_k - cum_{k-w}) / (t_k - t_{k-w}); NaN for k < w."""
    out = np.full(len(cum), np.nan)
    out[w:] = (cum[w:] - cum[:-w]) / (t[w:] - t[:-w])
    return out


def truth_frame(s: dict, w: int, rel: float) -> int | None:
    """First frame k with |Q_out_w - final| <= rel * final for every frame >= k, or
    None if the run didn't end steady."""
    q_out = windowed_rate(s["cum_out"], s["t"], w)
    q_in = windowed_rate(s["cum_in"], s["t"], w)
    final = q_out[-1]
    if not (np.isfinite(final) and abs(final - q_in[-1]) <= 0.01 * q_in[-1]):
        return None
    ok = np.abs(q_out - final) <= rel * final
    bad = np.flatnonzero(~ok)
    return int(bad[-1] + 1) if len(bad) else 0


def h_truth_frame(rec: Recording, rel: float) -> int:
    """First frame k with ||h_j - h_final|| <= rel * ||h_final|| for every j >= k."""
    final = np.asarray(rec.h[-1], dtype=float)
    norm = np.linalg.norm(final)
    dist = np.array([np.linalg.norm(np.asarray(row, dtype=float) - final) for row in rec.h])
    bad = np.flatnonzero(dist > rel * norm)
    return int(bad[-1] + 1) if len(bad) else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Steady-state criteria comparison")
    parser.add_argument("runs", nargs="+", help="run directories (runs/<key>)")
    parser.add_argument("--tols", type=float, nargs="+", default=[1e-2, 1e-3, 1e-4])
    parser.add_argument("--truth-rel", type=float, default=1e-3)
    parser.add_argument("--plot", default=None)
    args = parser.parse_args()

    recs = [Recording(Path(r)) for r in args.runs]
    print(f"crossing time (h) of each criterion below tol; Q / h truth = windowed Q_out / "
          f"depth field within {args.truth_rel:g} of final; * = before the later truth (premature)")
    print(f"{'run':<34} {'end h':>6} {'Q truth':>7} {'h truth':>7} " + " ".join(
        f"{c + ' ' + format(tol, 'g'):>11}" for c in steady.CRITERIA for tol in args.tols))
    labels, panels = [], []
    for rec in recs:
        s = rec.scalars
        cfg = rec.meta["configs"]
        rain = mm_per_hr_to_m_per_s(cfg["hydro"]["rain_mm_hr"])
        fi = rec.frame_interval
        w = steady.window_frames(fi)
        th = s["t"] / 3600.0
        k_q = truth_frame(s, w, args.truth_rel)
        k_h = h_truth_frame(rec, args.truth_rel) if k_q is not None else None
        k_truth = None if k_q is None else max(k_q, k_h)
        label = (f"{cfg['terrain']['generator']} {cfg['hydro']['rain_mm_hr']:g}mm/h "
                 f"K{cfg['hydro']['K_max']:g}")
        cells = []
        series = {}
        for c in steady.CRITERIA:
            series[c] = steady.criterion_series(s, fi, rain, c)
            for tol in args.tols:
                hits = np.flatnonzero(series[c] < tol)
                if not len(hits):
                    cells.append(f"{'-':>11}")
                    continue
                flag = "*" if k_truth is not None and hits[0] < k_truth else " "
                cells.append(f"{th[hits[0]]:>10.2f}{flag}")
        truth = (f"{th[k_q]:>7.2f} {th[k_h]:>7.2f}" if k_q is not None
                 else f"{'n/a':>7} {'n/a':>7}")
        print(f"{label:<34} {th[-1]:>6.1f} {truth} " + " ".join(cells))
        labels.append(label)
        panels.append((th, series, None if k_truth is None else th[k_truth]))

    if args.plot:
        fig, axes = plt.subplots(len(recs), 1, figsize=(7, 2.6 * len(recs)), squeeze=False)
        for ax, label, (th, series, t_truth) in zip(axes[:, 0], labels, panels):
            for c in steady.CRITERIA:
                ax.semilogy(th, series[c], label=c)
            if t_truth is not None:
                ax.axvline(t_truth, color="k", ls="--", lw=0.8, label="truth")
            for tol in args.tols:
                ax.axhline(tol, color="grey", lw=0.4)
            ax.set_title(label, fontsize=9)
            ax.set_ylim(1e-8, 1e2)
        axes[0, 0].legend(fontsize=8)
        axes[-1, 0].set_xlabel("t (h)")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=110)
        print(f"Saved {args.plot}")


if __name__ == "__main__":
    main()
