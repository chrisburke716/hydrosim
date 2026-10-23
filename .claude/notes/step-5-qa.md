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
  - The advective bound (about 220 s) then binds.
  - From about 4.3 h, the newly formed pit lake (S → 0, so K → K_max) makes the diffusive bound
    bind, at 12.5 s.

![time series](images/step-5-timeseries-default.png)

## Parameter sweep (12 h runs)

How the columns were computed:
- **Sheet depth:** the median h over land at 0.3 < ρ < 0.6 that is outside the pit region.
- **Lake:** pit-region cells (within 0.2R of the pit centre) with h > 0.5 m.
- **Q_out/Q_in:** averaged over the last frame.

| seed | R (km) | config | N | substeps | min diff. bound (s) | min adv. bound (s) | ms/step | t at Q_out = Q_in/2 (h) | Q_out/Q_in | max mass err | min h | sheet h median (mm) | lake η (m) | pit vol (m³) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 25 | default | 13,996 | 2,207 | 12.5 | 219 | 3.9 | 2.83 | 0.941 | 2.8e-15 | 0 | 26.62 | −171.549 ± 3.9e-4 | 8.786e6 |
| 0 | 25 | K_max 750 | 13,996 | 432 | 82.9 | 219 | 4.3 | 2.83 | 0.941 | 1.8e-15 | 0 | 26.62 | −171.549 ± 2.6e-3 | 8.786e6 |
| 0 | 25 | K_max 50,000 | 13,996 | 21,303 | 1.25 | 219 | 4.0 | 2.83 | 0.941 | 2.4e-14 | 0 | 26.62 | −171.549 ± 3.9e-5 | 8.786e6 |
| 0 | 25 | floor none | 13,996 | 2,207 | 12.5 | 219 | 3.6 | 2.83 | 0.941 | 2.3e-15 | 0 | 26.62 | −171.549 ± 3.9e-4 | 8.786e6 |
| 0 | 25 | floor hard | 13,996 | 2,207 | 12.5 | 219 | 3.6 | 2.83 | 0.941 | 4.3e-15 | 0 | 26.62 | −171.549 ± 3.9e-4 | 8.786e6 |
| 0 | 25 | rain 1 | 13,996 | 122 | 5,250 | 554 | 3.7 | 6.50 | 0.856 | 6.4e-16 | 0 | 6.64 | −193.213 (1 cell) | 8.861e5 |
| 0 | 25 | rain 50 | 13,996 | 6,333 | 4.5 | 119 | 3.8 | 1.50 | 0.941 | 2.6e-14 | 0 | 69.92 | −131.148 ± 6.6e-3 | 4.382e7 |
| 1 | 25 | default | 13,990 | 2,882 | 7.04 | 223 | 4.0 | 2.83 | 0.940 | 1.8e-15 | 0 | 26.66 | −170.969 ± 1.3e-3 | 8.828e6 |
| 2 | 25 | default | 13,916 | 2,788 | 7.12 | 245 | 3.6 | 2.83 | 0.941 | 2.3e-15 | 0 | 26.58 | −172.397 ± 8.8e-4 | 8.743e6 |
| 0 | 5 | default | 611 | 151 | 9.6e4 | 313 | 0.18 | 0.83 | 0.935 | 6.3e-16 | 0 | 6.34 | −154.443 (1 cell) | 3.884e5 |

What the sweep shows:
- **K_max converges, as DECISIONS §2/§9 asks.** Across 750 → 50,000, the lake level, captured
  volume, outflow fraction and hydrograph timing all agree to every printed digit. Only the lake
  tilt changes, and it scales exactly as 1/K_max: 2.6e-3, 3.9e-4, 3.9e-5 m.
  - The cost is in dt. The diffusive bound is set by the lake once it forms and scales as
    1/K_max: 82.9, 12.5 and 1.25 s. That gives 432, 2.2k and 21k substeps per 12 h.
- **Sheet depth scales as rain^0.6,** which is Manning's h ∝ q^(3/5):
  - ×10 rain gives ×4.01 depth (exponent 0.603)
  - ×5 rain gives ×2.63 depth (exponent 0.600)
- **Capture fraction matches Step 4.** Q_out/Q_in = 0.941 at steady state, the same as under
  constant K. The pit's catchment share doesn't depend on the conductance law, as it shouldn't.
- **No seed bias.** Across seeds the pit volume agrees to 1%, sheet depth to 0.3%, and t½ is
  identical. The lake η spread of about 0.7 m is set by a 3–4-cell lake at r = 300 m, as in
  Step 4.
- **Positivity and mass:**
  - min h = 0 exactly in every run.
  - The mass error is ≤ 3e-14.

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

## Finding: early-time dt is set by the frame interval

While films are thin, the diffusive bound and the advective bound (about 200–700 s, from
v = h^(2/3)√S/n) are both larger than a 10-minute frame. dt is then the frame interval, which
DECISIONS §3 explicitly lists as a bound, so results depend slightly on the recording cadence.

Default config, cumulative out/in at 3 h:

| frame interval | substeps | largest dt | out/in at 3 h |
|---|---|---|---|
| 2 min | 95 | 120 s | 0.2609 |
| 10 min | 52 | 600 s | 0.2583 |
| 30 min | 46 | 1,200 s | 0.2576 |
| 60 min | 42 | 2,720 s | 0.2538 |

The default 10-minute cadence is within 1% of the 2-minute one, and the converged results above
(lake levels, capture) don't depend on cadence. Decoupling them would need a dt_max or a factor
on the advective bound, either of which would change §3, so this is raised for review rather than
changed.

## Timing (input to Step 7)

| N | ms/step | substeps per simulated day, default | wall time per simulated day |
|---|---|---|---|
| 611 | 0.18 | ~300 | < 0.1 s |
| 13,996 | 3.6–4.3 | ~4.4k (12 h ×2) | ~17 s |
| 55,145 | 20.3 | 11,274 per 6 h, so ~45k/day | ~15 min |

- **Cost per step:** about 1.8–2× Step 4's (2.1 and 10.1 ms). The extra work is Manning's
  cbrt/sqrt/where per entry on top of Step 4's unoptimised repeated work, and is left for Step 7.
- **Step count:** far fewer substeps per day at N = 14k than Step 4 needed (~31k at constant
  K = 5000), because K = K_max only on lake edges.
- **Fine meshes stiffen:** at r = 150 m the lake has more interior edges, and the diffusive bound
  drops to 1.12 s (Δx² scaling from 2.8 s at r = 300 m). That case is already over PLAN §5's
  "a few ms" threshold.

## Independent code review

_Placeholder — filled in after the review._

## Verdict

_Pending review._
