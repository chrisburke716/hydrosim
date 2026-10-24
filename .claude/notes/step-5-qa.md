# Build Step 5 (Manning K, floor modes, K_max cap) — QA record

This is the manual QA done before asking for merge review of `step-5-manning-k` into `main`. The
automated checks are in `tests/test_conductance.py` (tier 2: Manning closed forms) and
`tests/test_stepper.py` (Step 4's acceptance tests re-run under Manning, plus bit-exact K
symmetry). The design is in `step-5-plan.md`.

Unless a run says otherwise, it uses:
- `cone_pit` from a dry start, sea level 0
- R = 25 km, r = 300 m
- 10 mm/hr with the 600 s onset ramp
- CFL 0.5 and 10-minute frames
- the defaults n = 0.035, K_max = 5000, `ramp` floor, h_min = 1 mm
- a 12 h run

All numbers are post-review, re-measured after the advective cfl fix (see below).

## Renders

**Depth after 6 h at the defaults** (log scale; navy is ocean):
- Sheet flow is about 1–3 cm deep, deepening downslope.
- Radial concentration lines run toward the coast.
- The pit holds a lake.

Step 4's constant K gave 0.1 mm sheet flow. Manning's K ≈ 0.07 m²/s on hillslopes is about 10⁵
times smaller than K_max, so water has to stand deeper to carry the same flux.

![depth at 6 h](images/step-5-depth-6h-default.png)

**Time series, same run.** Four things to read off it:
- **Hydrograph:** Q_out rises more slowly than under constant K, reaching Q_in/2 at 2.8 h.
- **Mass error:** ≤ 1e-15.
- **dt panel:**
  - At first every bound exceeds the frame, because thin films have tiny K and v, so dt is the
    600 s frame.
  - The advective bound (about 220 s pre-fix, about 115 s after the cfl fix) then binds.
  - From about 4.3 h, the newly formed pit lake (S → 0, so K → K_max) makes the diffusive bound
    bind, at 12.5 s.

![time series](images/step-5-timeseries-default.png)

## Parameter sweep (12 h runs)

How the columns were computed:
- **Sheet depth:** the median h over land at 0.3 < ρ < 0.6 that is outside the pit region.
- **Lake:** pit-region cells (within 0.2R of the pit centre) with h > 0.5 m.
- **Q_out/Q_in:** averaged over the last frame.

| seed | R (km) | config | N | substeps | min diff. bound (s) | min adv. bound (s) | ms/step | t at Q_out = Q_in/2 (h) | Q_out/Q_in | max mass err | min h | sheet h median (mm) | lake η (m) | pit vol (m³) | max limited |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 25 | default | 13,996 | 2,260 | 12.5 | 115 | 3.6 | 2.83 | 0.941 | 2.1e-15 | 0 | 26.62 | −171.549 ± 3.9e-4 | 8.786e6 | 0 |
| 0 | 25 | K_max 750 | 13,996 | 491 | 82.9 | 115 | 4.0 | 2.83 | 0.941 | 1.2e-15 | 0 | 26.62 | −171.549 ± 2.6e-3 | 8.786e6 | 0 |
| 0 | 25 | K_max 50,000 | 13,996 | 21,353 | 1.25 | 115 | 3.5 | 2.83 | 0.941 | 9.4e-15 | 0 | 26.62 | −171.549 ± 3.9e-5 | 8.786e6 | 0 |
| 0 | 25 | floor none | 13,996 | 2,260 | 12.5 | 115 | 3.3 | 2.83 | 0.941 | 2.8e-15 | 0 | 26.62 | −171.549 ± 3.9e-4 | 8.786e6 | 0 |
| 0 | 25 | floor hard | 13,996 | 2,260 | 12.5 | 115 | 3.3 | 2.83 | 0.941 | 2.9e-15 | 0 | 26.62 | −171.549 ± 3.9e-4 | 8.786e6 | 0 |
| 0 | 25 | rain 1 | 13,996 | 177 | 5,270 | 291 | 3.6 | 6.50 | 0.854 | 5.7e-16 | 0 | 6.63 | −193.204 (1 cell) | 8.861e5 | 0 |
| 0 | 25 | rain 50 | 13,996 | 6,358 | 4.5 | 59.5 | 3.5 | 1.50 | 0.941 | 2.9e-14 | 0 | 69.92 | −131.148 ± 6.6e-3 | 4.382e7 | 0 |
| 1 | 25 | default | 13,990 | 2,925 | 7.04 | 119 | 3.5 | 2.83 | 0.940 | 2.4e-15 | 0 | 26.66 | −170.969 ± 1.3e-3 | 8.828e6 | 0 |
| 2 | 25 | default | 13,916 | 2,813 | 7.12 | 128 | 3.5 | 2.83 | 0.941 | 4.6e-15 | 0 | 26.58 | −172.397 ± 8.8e-4 | 8.743e6 | 0 |
| 0 | 5 | default | 611 | 290 | 9.6e4 | 159 | 0.17 | 0.83 | 0.935 | 7.4e-16 | 0 | 6.34 | −154.443 (1 cell) | 3.884e5 | 0 |

What the sweep shows:
- **K_max converges, as DECISIONS §2/§9 asks.** Across 750 → 50,000, the lake level, captured
  volume, outflow fraction and hydrograph timing all agree to every printed digit. Only the lake
  tilt changes, and it scales exactly as 1/K_max: 2.6e-3, 3.9e-4, 3.9e-5 m.
  - The cost is in dt. The diffusive bound is set by the lake once it forms and scales as
    1/K_max: 82.9, 12.5 and 1.25 s. That gives 491, 2.3k and 21k substeps per 12 h.
- **Sheet depth scales as rain^0.6,** which is Manning's h ∝ q^(3/5):
  - ×10 rain gives ×4.01 depth (exponent 0.604)
  - ×5 rain gives ×2.63 depth (exponent 0.600)
- **Capture fraction matches Step 4.** Q_out/Q_in = 0.941 at steady state, the same as under
  constant K. The pit's catchment share doesn't depend on the conductance law, as it shouldn't.
- **No seed bias.** Across seeds the pit volume agrees to 1%, sheet depth to 0.3%, and t½ is
  identical. The lake η spread of about 0.7 m is set by a 3–4-cell lake at r = 300 m, as in
  Step 4.
- **Positivity and mass:**
  - min h = 0 exactly in every run.
  - The mass error is ≤ 3e-14.
- **The limiter never engages at the defaults** (max limited = 0 in every run). It is back to
  being DECISIONS §2's backstop; before the fix it clipped about 20 cells per frame.

## Floor modes

None of the three modes (`none`, `hard`, `ramp`) shows the "shell" artifact DECISIONS §2
anticipates, and they barely differ:
- **At 10 mm/hr,** Q_out/Q_in agrees across modes to 2% relative at 30 min (0.0097–0.0099), and
  to 0.1% from 1 h on.
- **At 1 mm/hr after 3 h,** out/in is 0.0564 under `none`, 0.0519 under `hard` and 0.0551 under
  `ramp`. That is an 8% spread, and the hard floor is the slowest to start runoff.

The reason is that **uniform rain never creates a wet/dry front.** Every cell gets the same rain,
so the island rises past h_min = 1 mm together:
- at 10 mm/hr this takes about 8 minutes, counting the ramp
- at 1 mm/hr it takes about an hour

A shell needs water spreading into dry cells, as from a wet h0, non-uniform rain or a point
source. None of those exists in v1. The render below compares `none`, `hard` and `ramp` at 1.25 h
and 1 mm/hr:
- All three are about 1.25 mm everywhere.
- Under `hard` nothing has moved yet.
- `none` and `ramp` already show faint drainage at the summit and the pit.

The floor choice can't be judged under uniform rain. Revisit it when non-uniform rain lands. The
default stays `ramp`.

![floor modes at 1 mm/hr](images/step-5-floor-modes-1mmhr-1.25h.png)

## Finding: early-time dt is set by the frame interval (accepted, your decision)

While films are thin, the diffusive bound and the advective bound are both larger than a frame.
dt is then the frame interval, which DECISIONS §3 explicitly lists as a bound, so results depend
slightly on the recording cadence.

Default config, cumulative out/in at 3 h:

| frame interval | substeps, pre-fix | out/in, pre-fix | substeps, post-fix | largest dt, post-fix | out/in, post-fix |
|---|---|---|---|---|---|
| 2 min | 95 | 0.2609 | 109 | 120 s | 0.2609 |
| 10 min | 52 | 0.2583 | 83 | 600 s | 0.2603 |
| 30 min | 46 | 0.2576 | 76 | 1,200 s | 0.2599 |
| 60 min | 42 | 0.2538 | 74 | 1,360 s | 0.2597 |

- **Pre-fix:** the spread from 2 to 60 min was 3%.
- **Post-fix:** the halved advective bound binds earlier, and the spread is 0.5%. The default
  10-minute cadence is now within 0.25% of the 2-minute one.
- **Decision:** accepted and documented. Revisit when Step 6 sets recording cadences.

## Timing (input to Step 7)

| N | ms/step | substeps per simulated day, default | wall time per simulated day |
|---|---|---|---|
| 611 | 0.17 | ~580 | < 0.1 s |
| 13,996 | 3.3–4.0 | ~4.5k | ~16 s |
| 55,145 | 17.4 | 11,317 per 6 h, so ~45k/day | ~13 min |

- **Cost per step:** about 1.7× Step 4's (2.1 and 10.1 ms). The extra work is Manning's
  cbrt/sqrt/where per entry on top of Step 4's unoptimised repeated work, and is left for Step 7.
- **Step count:** far fewer substeps per day at N = 14k than Step 4 needed (~31k at constant
  K = 5000), because K = K_max only on lake edges.
- **Fine meshes stiffen:** at r = 150 m the lake has more interior edges, and the diffusive bound
  drops to 1.12 s (Δx² scaling from 2.8 s at r = 300 m). That case is already over PLAN §5's
  "a few ms" threshold.

## Independent code review

The review ran as a fresh background agent with no context from the implementation session. It
did a manual pass with probes and mutation testing, and also ran the built-in `/code-review`
skill (effort high) against `main...step-5-manning-k`.

**No correctness bugs** were found in the Manning formula, upwinding, tie symmetry, mass or
positivity:
- K_ij == K_ji holds bit-exactly.
- NaN/inf were probed at subnormal and negative-roundoff h, S < ε, and masked-off d = 0.
- The QA numbers reproduced exactly.
- **Mutation testing:** 17 of 21 mutations were killed. They included:
  - dropping the cap
  - using the receiver's depth
  - swapped exponents
  - three wrong smoothsteps
  - the floor applied after the power
  - the old tie rule

Before acting I reproduced the load-bearing claims:
- **Limiter clipping:** 20–72 cells per frame.
- **Inert test fixture:** K_max = 50 and 5000 give bit-identical runs.
- **Config:** NaN `manning_n` is accepted.
- **ε saturation depth:** (5000 · 0.035 · 1e-6)^0.6 = 5.6 mm.

**Fixed (your decision):**
- **The positivity limiter engaged on every frame,** ranked first by both passes.
  - **Cause:** §3's bare per-edge d/v bound. A cell draining through several downhill edges
    could export up to 1.15× its contents per step.
  - **Fix:** cfl now multiplies the advective bound too, dt_adv = cfl · min d/v. This deviates
    from §3 as written and is recorded in the plan's revision block and the `advective_dt`
    docstring.
  - **Result:** the limiter is never engaged at the defaults, and substeps rose only about 2%.
  - **Test:** the tier-1 mass test now runs at cfl = 1, so it still covers limited steps.

**Fixed (mechanical; no change for valid inputs):**
- **`_S_EPS` comment:** it claimed the cap saturates above about 1e-5 m; the true depth is about
  5.6 mm at the defaults.
- **sqrt:** `sqrt(max(S, ε))` became `max(sqrt(S), √ε)`, which is bit-identical and saves one
  pass. The 6 h run is unchanged to the last digit.
- **Validation:**
  - NaN/inf `manning_n` and inf `h_min` are now rejected.
  - NaN edge lengths (from bad coordinates) are now rejected.
  - The `run()` docstring's "stable_dt is inf" claim was softened.
- **Test gaps from mutations that survived:**
  - `test_run_honours_advective_bound`, verified by mutation to catch an ignored advective bound
  - uncapped v under the cap
  - a 3-4-5 diagonal edge length, which tells L2 from L1
  - The `dry_start_run` docstring wrongly said K_max = 50 kept a lake from slowing the test. No
    lake forms there; the cap is exercised by the lake-at-rest and symmetry tests.

**Accepted as trade-offs (your decision):**
- **Early-time dt is set by the frame interval.** See the finding above; post-fix the spread is
  0.5%.
- **Degenerate coastline tie.** A dry active vertex at z exactly equal to sea_level, next to the
  ocean, takes the ocean's depth at the tie, giving K = K_max and stable_dt ≈ 0.01 s. The flux is
  still zero, and continuous generators never produce it. It is noted in `edge_conductance`'s
  docstring.

**Deferred to Step 7:** the efficiency suggestions:
- computing K once per undirected edge
- a single clamp in place of the trailing `where`s
- a reciprocal-d advective min

**Equivalent mutant, not tested:** removing the final `where(wet)` gate only differs at
negative-roundoff h under `none`.

Numbers after the fixes:
- 81 tests pass, up from 75 at the first draft.
- The sweep, frame table and timing above are all post-fix.

## Verdict

No outstanding issues. Ready to merge pending your review.
