# Build Step 4 (diffusive-wave loop, constant K) — QA record

Manual QA done before asking for merge review of `step-4-diffusive-wave` into `main`. Automated
test results aren't repeated here; see `tests/test_stepper.py` for the tier 1/2/3 checks, and
`step-4-plan.md` for the design and its "revised during implementation" block.

All runs below use `cone_pit` from a dry start, sea level 0, r = 300 m, CFL 0.5, 10-minute
frames and the default 600 s rain onset ramp, with a 6-hour run unless stated otherwise. The
ramp was added after code review (see below), and every number here was re-measured with it.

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
- **Steady state:** Q_out tracks Q_in from the first frame and settles at 0.94 Q_in, and storage
  grows linearly as the pit captures its catchment.
- **Mass error:** ≤ 2e-13 throughout.
- **dt:** at most 60 s (t_ramp/10) during the ramp, then the 2.81 s diffusive bound.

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
| 0 | 25 | 50 | 10 | 13,996 | 115 | 281 | 2.4 | 0.941 | 1.2e-15 | 0 | (sheet flow > 1 cm; n/a) | 4.344e6 |
| 0 | 25 | 500 | 10 | 13,996 | 790 | 28.1 | 2.1 | 0.941 | 9.3e-15 | 0 | −179.201 ± 2.7e-3 | 4.344e6 |
| 0 | 25 | 5000 | 10 | 13,996 | 7,663 | 2.81 | 2.1 | 0.941 | 1.5e-13 | 0 | −179.081 ± 2.9e-4 | 4.345e6 |
| 0 | 25 | 5000 | 1 | 13,996 | 7,663 | 2.81 | 2.1 | 0.941 | 1.5e-13 | 0 | −194.416 (1 cell) | 4.345e5 |
| 0 | 25 | 5000 | 50 | 13,996 | 7,663 | 2.81 | 2.1 | 0.941 | 1.6e-13 | 0 | −150.183 ± 8.6e-3 | 2.173e7 |
| 0 | 5 | 5000 | 10 | 611 | 7,091 | 3.03 | 0.10 | 0.932 | 1.7e-13 | 0 | −155.712 (1 cell) | 1.997e5 |
| 1 | 25 | 5000 | 10 | 13,990 | 7,842 | 2.74 | 2.1 | 0.941 | 1.7e-14 | 0 | −178.376 ± 8.0e-5 | 4.342e6 |
| 2 | 25 | 5000 | 10 | 13,916 | 7,663 | 2.81 | 2.6 | 0.941 | 1.7e-13 | 0 | −178.577 ± 8.8e-4 | 4.344e6 |

What the sweep shows:
- **dt ∝ 1/K exactly:** 281, 28.1 and 2.81 s. That is consistent with DECISIONS §9's estimate
  of Δx²/(4K) ≈ 4.5 s at K = 5000, which is 2.25 s after the CFL 0.5 factor.
- **Captured volume and outflow fraction don't depend on K.** The volume is 4.34e6 m³ at all
  three K values. The pit catches about 5.9% of the island's rain. The figure was 4.41e6 m³
  before the ramp; the 1.4% drop is exactly the ramp's missing half-ramp of rain, 300 s out
  of 6 h.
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

The per-step cost is about 0.17 µs per vertex, linear in N. It is **unoptimized numpy**: the
review found 10–20% of repeated work per substep (w·K is computed twice, and A and η gathers
are repeated), which was deliberately left for Step 7. By PLAN §5's rule of thumb ("add
numba if steps cost more than a few ms"), N = 14k is already borderline and 55k is over. That
decision belongs to Step 7, after Manning K changes the per-step work.

## Dry-start first substep (fixed in review)

Before the fix, the whole island is dry at t = 0, so nothing conducts and the diffusive bound
is infinite. The first substep therefore took the full 600 s frame, putting 1.7 mm of rain
everywhere with no runoff and then releasing it as a burst: Q_out peaked at about 1.8 Q_in at
20 min. You chose DECISIONS §3/§5's own remedy:
- **The fix:** a linear onset ramp g(t) = min(1, t/t_ramp) with dt ≤ t_ramp/10 during the
  ramp. The config field is `rain_ramp_s`, which defaults to 600 s; 0 gives a sharp onset with
  no cap.
- **After the fix:** the burst is gone (see the time series), and the largest dt taken is 60 s.
- **Cost:** about 170 extra substeps per run, all in the first 10 minutes.

## Independent code review

The review ran in a fresh background agent with no context from the implementation session.
That agent reviewed the diff by hand, with probes, and also ran the built-in `/code-review`
skill (effort high) against `main...step-4-diffusive-wave`. Both passes found **no correctness
bugs in flux, limiter or mass bookkeeping**:
- **Antisymmetry:** the donor-α choice keeps the flux antisymmetric.
- **Positivity:** h stays ≥ 0 when rain is ≥ 0.
- **Q_out:** it is exactly the flux into the ocean.
- **Stress test:** cfl = 1, K ∈ {5, 5000} and both generators give min h = 0 and mass error
  ≤ 2.5e-13.
- **Mutations:** a sign error, a missing 1/A, or a wrong donor for α is each caught by a tier-2
  test.

Before acting I reproduced the load-bearing claims:
- **Dry start:** frame 1 is a single 600 s substep.
- **Coverage test:** the frame-coverage test was tautological. I replaced the substep snap with
  `t = t_target`, which skips time; that still passed every test before the fix, and is caught
  after it.
- **Inflow:** `cum_in` matches R0·ΣA·t to 2e-14.

**Fixed (mechanical; no change for valid inputs):**
- **Frame-coverage test.** `test_frames_on_schedule` now bounds `cum_in` against the analytic
  ramp integral. The time-skipping mutation is now caught.
- **Input guards:**
  - `run()` validates `t_end` and `frame_interval`.
  - `h0` must be full shape, ≥ 0, and equal to sea_level − z on Dirichlet cells, so a zeroed
    ocean would no longer silently stop donating.
  - `Problem.from_arrays` and `from_tiers` reject a non-finite or zero A on active cells.
  - `from_tiers` checks the mesh → terrain → partition key chain.
  - Tests were added for these guards.
- **Shared Tier C rule.** `partition.csr_rows` and `partition.active_edges` now hold the
  active-edge rule in one place, shared by Tier C and `Problem`.
- **`edge_conductance` docstring.** It wrongly claimed K is symmetric on exact ties; it isn't
  (the flux there is zero, but `stable_dt` sees the asymmetry). It now carries a Step 5 note:
  Manning K peaks as S → 0, so break ties symmetrically there.
- **`step` docstring** now states that positivity assumes rain ≥ 0. This matters for the future
  sink hook in DECISIONS §5.
- **`hydro_run.py`:**
  - a single-frame run no longer crashes the snapshots
  - the mass error is normalised by max(inflow, initial storage), so a no-rain run doesn't
    report 0 regardless of the actual imbalance
  - out/in no longer divides by zero
- **Doc corrections:**
  - `dry_start_run`'s substep count
  - the plan's `stable_dt` arithmetic (0.625, not 1.25)
  - the plan's stale `edge_conductance` signature
  - the module docstring's mass-error figure
- **Test cleanup:** an unused fixture argument and an inline import.

**Fixed (your decision):**
- **Dry-start first frame**, ranked first by both passes. Fixed with the rain onset ramp and
  the t_ramp/10 cap; see "Dry-start first substep" above.

**Accepted as trade-offs (your decision):**
- **Repeated per-substep work** (10–20% overhead). Left for Step 7, the benchmark and numba step,
  because Step 5 rewrites the conductance anyway. The timings above are labelled unoptimized.

**Accepted as trade-offs:**
- **The flat-surface test's ulp bound has no margin.** The review swept seeds, both generators
  and about 1,000 values of c: the worst case is exactly 1.0× the bound. That is deterministic,
  so the test isn't flaky. The bound is derived, not fitted, so it stays.
- **The lake-at-rest test can't detect broken gating**, because α = 0 on dry land gives zero
  flux regardless. Gating is tested directly by `test_dry_donor_does_not_conduct`.

Numbers after the fixes:
- 61 tests pass, up from 55 at the first draft.
- The sweep was fully re-run with the ramp; the tables above are post-fix.

## Verdict

No outstanding issues. Ready to merge pending your review.
