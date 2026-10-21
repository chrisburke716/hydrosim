# Build Step 4 (diffusive-wave loop, constant K) — QA record

Manual QA done before asking for merge review of `step-4-diffusive-wave` into `main`. Automated
test results aren't repeated here; see `tests/test_stepper.py` for the tier 1/2/3 checks, and
`step-4-plan.md` for the design and its "revised during implementation" block.

All runs below use `cone_pit` from a dry start, sea level 0, r = 300 m, CFL 0.5 and 10-minute
frames, with a 6-hour run unless stated otherwise.

## Implementation findings already folded in

- **The prognostic variable is h, not η** (your decision). Storing η closed mass only to 6e-12
  relative per simulated hour, an error that accumulates with the step count. The cause was
  confirmed by scaling the relief from 1000 m to 100 m, which dropped the error 30×. Storing h
  closes mass to ≤ 2e-13 over 7.5k steps, and to about 1e-14 over 400.
- **Net inflow is summed from per-entry differences**, not computed as a CSR matvec. The matvec
  form isn't zero on a flat surface.
- **The QA metric was wrong at first.** `RunResult.min_dt` included each frame's shortened
  landing substep, which made dt look seed-dependent, from 0.46 to 1.95 s. It was replaced with
  `dt_bound_min`, the diffusive bound itself. That bound comes out at 2.74–2.81 s on every seed,
  and it equals the purely geometric `cfl · min A / (K Σ w)`.

## Renders

**Depth after 6 h at K = 5000** (log scale; tan is dry or below 1e-7 m, navy is ocean):
- Sheet flow covers the whole island at about 0.1 mm.
- The pit holds a deep lake.
- A thinner ring marks the pit's rim divide, and the summit is thinnest.

![depth at 6 h](images/step-4-depth-6h-K5000.png)

**Time series, same run.**
- **Steady state:** reached by about 30 min. Q_out then holds steady at 0.94 Q_in, and storage
  grows linearly as the pit captures its catchment.
- **Mass error:** ≤ 2e-13 throughout.
- **The Q_out spike at 20 min is an artifact; see "Open item" below.**

![time series](images/step-4-timeseries-K5000.png)

## Parameter sweep

How the columns were computed:
- **Q_out/Q_in:** averaged over the last frame.
- **Pit-region volume:** Σ A h within 0.2R of the pit centre, which is essentially the captured
  lake.
- **Lake η:** the mean ± std of the free surface over pit-region cells with h > 1 cm.
- **dt bound:** `dt_bound_min`, re-measured with separate 1-hour runs after the metric fix; it
  is constant in time once the island is wet.

| seed | R (km) | K (m²/s) | rain (mm/hr) | N | substeps (6 h) | dt bound (s) | ms/step | Q_out/Q_in | max mass err | min h | lake η (m) | pit-region vol (m³) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 25 | 50 | 10 | 13,996 | 106 | 281 | 2.5 | 0.941 | 1.3e-15 | 0 | (sheet flow > 1 cm; n/a) | 4.411e6 |
| 0 | 25 | 500 | 10 | 13,996 | 771 | 28.1 | 2.1 | 0.941 | 9.5e-15 | 0 | −179.060 ± 2.7e-3 | 4.408e6 |
| 0 | 25 | 5000 | 10 | 13,996 | 7,491 | 2.81 | 2.2 | 0.941 | 1.5e-13 | 0 | −178.944 ± 2.9e-4 | 4.408e6 |
| 0 | 25 | 5000 | 1 | 13,996 | 7,491 | 2.81 | 2.1 | 0.941 | 1.5e-13 | 0 | −194.376 (1 cell) | 4.408e5 |
| 0 | 25 | 5000 | 50 | 13,996 | 7,491 | 2.81 | 2.1 | 0.941 | 1.6e-13 | 0 | −149.828 ± 8.7e-3 | 2.204e7 |
| 0 | 5 | 5000 | 10 | 611 | 6,931 | — | 0.10 | 0.932 | 1.7e-13 | 0 | −155.691 (1 cell) | 2.026e5 |
| 1 | 25 | 5000 | 10 | 13,990 | 7,666 | 2.74 | 2.0 | 0.941 | 2.0e-14 | 0 | −178.226 ± 8.0e-5 | 4.405e6 |
| 2 | 25 | 5000 | 10 | 13,916 | 7,491 | 2.81 | 2.1 | 0.941 | 1.7e-13 | 0 | −178.437 ± 3.9e-4 | 4.406e6 |

What the sweep shows:
- **dt ∝ 1/K exactly:** 281, 28.1 and 2.81 s. That is consistent with DECISIONS §9's estimate
  of Δx²/(4K) ≈ 4.5 s at K = 5000, which is 2.25 s after the CFL 0.5 factor.
- **Captured volume and outflow fraction don't depend on K.** The volume is 4.41e6 m³ at all
  three K values. The pit catches about 5.9% of the island's rain.
- **Captured volume scales linearly with rain rate:** 1 → 10 → 50 mm/hr gives ×10, then ×5.
- **Lake tilt shrinks as 1/K.** The lake η std falls from 2.7e-3 m to 2.9e-4 m between K = 500
  and 5000. That is DECISIONS §2's tilt ≈ qL/K trade-off, seen directly.
- **No seed bias.** Across seeds the captured volume agrees to 0.1%, and lake levels agree to
  within about 0.7 m. The levels are measured on only 3 lake cells at r = 300 m.
- **The R = 5 km pit is a single vertex**, as Step 3 already found. Its numbers aren't comparable
  with the rest.
- **Positivity:** min h = 0 exactly in every run.

## Timing (early data point for Step 7)

| N | ms/step | substeps per simulated day at K = 5000 | wall time per simulated day |
|---|---|---|---|
| 611 | 0.10 | ~31k | ~3 s |
| 13,996 | 2.1–2.5 | ~31k | ~70 s |
| 55,145 | 10.1 | ~31k | ~5 min |

The per-step cost is about 0.17 µs per vertex, linear in N. By PLAN §5's rule of thumb ("add
numba if steps cost more than a few ms"), N = 14k is already borderline and 55k is over. That
decision belongs to Step 7, after Manning K changes the per-step work.

## Open item: dry-start first substep

At t = 0 the whole island is dry, so nothing conducts, the diffusive bound is infinite, and the
first substep takes the full 600 s frame interval. That puts 1.7 mm of rain everywhere with no
runoff, then releases it as a burst: Q_out peaks near 1.8 Q_in at 20 min. The step itself is exact
(forward Euler on dh/dt = rain with no flux), but the transient is distorted for the first frame.

This is the sharp-onset case that DECISIONS §3's `t_ramp/10` dt cap addresses. That cap belongs
with the non-constant g(t), which is out of scope for this step.

_Your decision is pending: see the code-review triage._

## Independent code review

_Placeholder: filled in after the `/code-review` pass and triage._

## Verdict

_Pending code review._
