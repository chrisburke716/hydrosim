# Step 7 QA — benchmark + numba, K_max sweep, steady-state criteria

_Branch `step-7-benchmark`, 2026-10-24. Plan: [`step-7-plan.md`](step-7-plan.md). M2, 8 cores,
single-threaded._

Unless noted, runs use:
- R = 25 km, r = 300 m (N = 13,996, with 8,611 active)
- 10 mm/hr with the 600 s ramp
- the default `HydroConfig` (n = 0.035, K_max = 5,000, `ramp` floor)
- 10-minute frames

## 1. numba: bit-identical, ~5× faster

The two kernels in `hydro/kernel.py` reproduce the numpy reference **bit for bit**. That is a
deviation from the plan, which expected roundoff differences and a code-version bump:
- **How:** K and v are computed once per undirected edge. Every per-row sum is accumulated in CSR
  entry order, as `bincount` does. Q_in and Q_out stay numpy pairwise sums.
- **Evidence:**
  - `tests/test_kernel.py` asserts exact equality of K, both dt bounds, h_new, Q_out and
    n_limited, across all floor modes, with the limiter engaged, on a flat lake at rest, and
    over a whole trajectory.
  - A fresh 12 h `cone_pit` recording is **byte-identical** to the step-6 numpy recording in
    `frames.f32` and `scalars.f64`.
- **Consequences:** `_STEPPER_CODE_VERSION` stays at 2, and existing runs remain valid to
  extend.

`scripts/benchmark_step.py`: `cone_pit` spun up 6 h to a wet state with a lake, median of 50
substeps.

| N | edges | numpy cond. | stable | adv | step | **numpy substep** | numba bounds | numba flux | **numba substep** | speedup | ns/edge |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3,584 | 6,642 | 0.34 | 0.10 | 0.03 | 0.31 | **0.82 ms** | 0.08 | 0.07 | **0.17 ms** | 4.9× | 25 |
| 13,996 | 26,176 | 1.52 | 0.42 | 0.13 | 1.19 | **3.42 ms** | 0.34 | 0.37 | **0.74 ms** | 4.6× | 28 |
| 27,718 | 51,987 | 4.54 | 0.92 | 0.27 | 3.30 | **9.99 ms** | 0.74 | 0.83 | **1.73 ms** | 5.8× | 33 |
| 55,145 | 103,815 | 8.20 | 1.62 | 0.58 | 5.69 | **16.54 ms** | 1.42 | 1.56 | **3.09 ms** | 5.4× | 30 |

A whole 600 s frame, including the per-frame numpy `discharge()` diagnostic, gives the same
speedups: 4.4× at 14k with 48 substeps, and 5.2× at 55k with 537 substeps (9.3 s down to 1.8 s).

What this shows:
- **Cost is linear in edges, at ~30 ns/edge.** At 55k a substep is still 3 ms. That is the
  bandwidth of three passes over the edge arrays and the CSR rows.
- **Further speed** would need `parallel=True`, which races on the scatter, or semi-implicit
  stepping. Both are out of scope, and neither is needed at these sizes.

## 2. A new test terrain: `cone_lake`

The plan assumed `cone_pit`'s pit would spill within days. A priority flood showed otherwise:
- **The pit is huge:** it holds 6.35×10⁹ m³ below its 514 m spill level and catches about 6% of
  the island, so it fills only after **~8,700 h, about a simulated year**.
- **Your call:** you suggested a shallower pit. `cone_pit` itself stays, because the Tier C
  sub-sea-level tests depend on it.
- **`cone_lake`:** the same Gaussian-dent form, with centre ρ = 0.45, σ = 0.12 R and depth 0.228.
  - A dent only closes a basin on the cone's slope once depth > √e·σ ≈ 1.65σ, and 0.228 is 1.9σ.
  - The result is 8 m deep at spill, with 28 cells (about 2.5 km across) catching 10% of the
    island.
  - It **spills at ~17 h** and is steady by ~25 h at 10 mm/hr.
- Tier-2 tests cover the closed form and the existence of a closed basin.

![cone_lake 48 h](images/step-7-cone-lake-timeseries.png)

**Mass error grows with substep count:**

| substeps | mass error |
|---|---|
| 42k | 8e-13 |
| 207k | 1.4e-12 (`cone_lake` at 1 mm/hr, 240 h) |

This is the slow growth Step 4 documented for storing h, still far below anything visible. It is
the same with numpy, since the paths are bit-identical.

## 3. K_max sweep (`scripts/kmax_sweep.py`, `cone_lake`, 48 h)

How the columns are defined:
- **Lake:** the closed-basin cells from a priority flood of z.
- **Lake η:** the area-weighted mean over the lake. **Tilt:** max − min η over the lake.
- **t₉₉.₉:** when Q_out first reaches 99.9% of Q_in.

| N | K_max | substeps per day | min diffusive bound | ms/substep (incl. frame overhead) | t₉₉.₉ | lake η at 48 h | tilt at 48 h | Q_out/Q_in |
|---|---|---|---|---|---|---|---|---|
| 14k | 750 | 3,208 | 25.2 s | 1.04 | 31.5 h | 296.567 m | 0.658 m | 0.999997 |
| 14k | 1,500 | 6,358 | 12.6 s | 0.97 | 27.3 h | 296.267 m | 0.348 m | 1.000000 |
| 14k | **5,000** | 20,984 | 3.78 s | 0.83 | 24.5 h | 296.067 m | 0.106 m | 1.000000 |
| 14k | 15,000 | 62,636 | 1.26 s | 0.78 | 23.8 h | 296.021 m | 0.041 m | 1.000000 |
| 14k | 50,000 | 207,204 | 0.378 s | 0.76 | 23.5 h | 296.005 m | 0.020 m | 1.000000 |
| 55k | 750 | 14,900 | 5.53 s | 3.40 | 31.7 h | 296.830 m | 0.661 m | 0.999998 |
| 55k | **5,000** | 98,380 | 0.829 s | 3.21 | 25.5 h | 296.430 m | 0.110 m | 1.000000 |

What the sweep shows:
- **It converges, as DECISIONS §2 asks.**
  - The lake level's distance from the K = 50,000 value falls roughly as 1/K_max:
    +0.56, +0.26, +0.06 and +0.016 m.
  - The hydrographs overlay exactly until the spill. Afterwards a lower cap fills and settles
    the spill more slowly: t₉₉.₉ is 31.5 h at 750 and 24.5 h at 5,000.
- **The tilt is mesh-independent:** 0.66 and 0.11 m at both 14k and 55k, as q·L/K_max predicts.
  - Above about 15k it stops shrinking as 1/K. The basin's max − min also includes the outlet
    sill, where uncapped Manning flow sets the slope.
  - At 5,000 the 0.11 m across 2.5 km is below §2's ~0.3 m-across-5-km estimate.
- **Cost:** substeps per day are ∝ K_max because the lake sets the diffusive bound.
  - At 14k the K = 5,000 default is about 17 s of wall time per simulated day.
  - At 55k it is about 5 min per simulated day, versus about 27 min per simulated day under
    numpy.
- **The 55k lake sits 0.36 m higher than the 14k one.** That comes from resolving the spill sill
  differently, not from K.
- **Decision (yours): keep K_max = 5,000.** It is confirmed on analytic terrain, to be revisited
  on real terrain at Step 8.

![K_max sweep 14k](images/step-7-kmax-sweep-14k.png)

## 4. Steady-state criteria (`hydrosim/hydro/steady.py`, `scripts/steady_compare.py`)

Every candidate is a dimensionless value over a ~1 h window (6 frames):
- **mass:** |ΔI − ΔO| / ΔI (§8 candidate 2)
- **dhdt:** the window max of max |dh/dt|, divided by the rain rate (candidate 1, normalised so
  that one threshold works across rain rates)
- **dq:** `dq_rel_window` (candidate 3)

Two "truth" times are used:
- **Q truth:** from then on, the windowed Q_out stays within 0.1% of its final value.
- **h truth:** from then on, ‖h − h_final‖₂ / ‖h_final‖₂ ≤ 1e-3.

Q truth is the later of the two in every run, so it is the yardstick below. It is close to what
`mass` measures, which is why the independent h truth was added: it confirms that the depth field
has already settled by the time the outlet has.

Crossing times are in hours: the first frame where the criterion is below the tolerance, which is
what `--until-steady` stops on. `*` marks a crossing before the truth time, i.e. a premature
stop.

| run | end | Q truth | h truth | mass 1e-2 | mass 1e-3 | mass 1e-4 | dhdt 1e-2 | dhdt 1e-3 | dhdt 1e-4 | dq 1e-2 | dq 1e-3 | dq 1e-4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cone, 1 mm/h | 96 | 18.67 | 16.83 | 16.33* | 18.67 | 20.50 | 20.17 | 22.17 | 24.00 | 15.17* | 18.00* | 20.00 |
| cone, 10 mm/h | 67.5 | 7.83 | 6.83 | 7.00* | 7.83 | 8.67 | 8.50 | 9.33 | 10.00 | 7.00* | 8.00 | 8.67 |
| cone, 50 mm/h | 12 | 4.50 | 3.67 | 4.00* | 4.50 | 5.00 | 5.00 | 5.33 | 5.67 | 4.33* | 4.67 | 5.17 |
| cone_lake, 1 mm/h | 240 | 158.67 | 152.00 | 152.33* | 158.67 | 164.83 | 166.67 | 173.00 | 179.17 | 22.67* | **25.83*** | 166.33 |
| cone_lake, 10 mm/h | 48 | 24.83 | 23.50 | 21.50* | 24.83 | 28.17 | 29.50 | 32.83 | 36.17 | 9.17* | 26.67 | 30.00 |
| cone_lake, 50 mm/h | 24 | 9.00 | 8.50 | 7.33* | 9.00 | 10.67 | 11.33 | 13.00 | 14.67 | 8.67* | 10.33 | 12.00 |
| cone_pit, 10 mm/h (closed) | 76.8 | n/a | n/a | — | — | — | — | — | — | 7.00 | 8.50 | — |

What the comparison shows:
- **mass < 1e-3 lands on the truth time in every open run** and is never premature.
  - At 1e-2 it is premature everywhere, by 0.5–6.3 h.
  - On the closed `cone_pit` it plateaus at the pit's capture fraction (0.059) and never fires.
    That is the honest answer, and `--t-end-hr` caps the run.
  - It is smooth and monotone after the spill, and costs nothing.
  - Caveat (§8): it is blind to a basin catching less than about the tolerance's share of the
    island. Per-catchment balance (Step 9) would close that gap.
- **dhdt** is never premature, but it is conservative: 0.5–1.5 h late on `cone` and 2–8 h late
  on the lakes at 1e-2. Lower tolerances only add delay.
  - It sits above 1 for most of a fill, because channel cells accumulate faster than rain falls.
  - It never fires on the closed pit.
- **dq** behaves exactly as §8 describes ("isolates rivers settled from lakes still leveling"),
  and that is the problem for a stop criterion:
  - With `cone_lake` filling at 1 mm/h, dq dropped below 1e-3 at 25.8 h, **133 h before truth**.
  - On `cone_pit` it reports "steady" at 8.5 h and then **spikes** back to about 1e-2 each time
    the lake's edge floods a new cell. The discharge field changes abruptly there.
  - At 1e-4 it is safe in every open run, but it fires on the closed pit only by luck of the
    spikes.
  - It is still the right diagnostic for "are the rivers settled?" and stays in the plot and
    the viewer readout.

**Decision (yours): `mass < 1e-3` is the `--until-steady` default**
(`steady.DEFAULT_CRITERION`), recorded in DECISIONS §8. dq and dhdt stay as displayed
diagnostics. K_max = 5,000 is recorded as confirmed in DECISIONS §2 and PLAN §7.

![criteria per run](images/step-7-steady-criteria.png)

## Code review

_Placeholder: filled in after the independent review._
