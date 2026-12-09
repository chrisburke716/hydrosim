# Build Step 9 QA: accumulation diagnostic

Branch `step-9-accumulation`. Plan: [`step-9-plan.md`](step-9-plan.md).

**Tests:** 164 pass, up from 151 on main.
- 13 new tests in `tests/test_accumulation.py`.
- The three acceptance tests together take about 4 s.

## What was built

- **`depressions.flood_tree`:** the priority flood also returns the pop order and parent tree.
  - `priority_flood` and `spill_surface` delegate to it, and their fill output is unchanged. The
    prefill initial condition uses it, so this matters.
- **`diagnostics/accumulation.py`:**
  - MFD routing on the filled surface, ∝ `w_ij·Δfill`
  - flats and lakes follow the flood parent
  - one `spsolve_triangular` in reverse pop order
  - catchments from the parent tree's ocean roots
  - the sim's per-vertex through-flow
  - per-catchment balance and `compare_frame`
- **`scripts/accumulation_compare.py runs/<key>`:**
  - tables
  - `panels.png` (log a, log flow, their ratio, a scatter)
  - `catchments.png`
  - `--timeseries` → `catchments_t.png`
- **Viewer:** "accumulation" and "catchments" checkboxes, and `view_run --overlay/--catchments`.
- **No trajectory, cache-key or run-key change.**

## Deviation from the plan (you accepted it): the catchment balance

The plan's per-catchment balance was *rain in vs sim flux to the ocean*. On real terrain that
doesn't balance even at steady state.

- On seed 0, catchment 1 delivers only 29% of its rain straight to the sea.
- The "rest" group of tiny coastal catchments receives 205% of its own.

**Why:** rivers don't respect the parent tree's divides.
- The sim and MFD both spread flow across them, all along a river.
- The routed flow crossing tree divides over land sums to about 3× the island's rain, because one
  unit of water crosses several times.
- Re-rooting on the dominant MFD receiver cuts that by only about 21%.

**What I did:**
- The balance uses the net flux across the catchment's **whole boundary**: coast and divides.
- `rain − net_out` is then exactly that catchment's storage change, so `out/in → 1` at steady
  state for *any* partition. That makes it a valid per-catchment steady criterion (§8 candidate 4).
- The "to ocean" share is kept as an informational column only.

## Agreement: channels vs lakes

These are steady state, prefilled `ridged` at 14k (r = 300 m), with channels at ≥ 1 km² drainage
area.

| run | channels: median \|log₁₀ flow/a\| | within 10% | lakes: median \|log₁₀ flow/a\| | within 10% |
|---|---|---|---|---|
| seed 0 (295 h) | 0.035 | 57% | 0.555 | 18% |
| seed 1 (153 h) | 0.037 | 55% | 0.752 | 12% |
| seed 2 (83 h) | 0.039 | 53% | 0.589 | 17% |
| `cone` (steady, no basins) | 0.039 | 54% | — | — |
| `cone_lake` (48 h) | 0.040 | 53% | 0.552 | 11% |

**Channels agree to about 8%** (median), and that is the same on the cone, which has no channels
at all.
- So it's the irreducible difference between MFD's `w·Δfill` split and the sim's Manning split,
  `h^{5/3}√S`. Manning concentrates flow into the deeper path.
- Large rivers agree better: within 10% is 57 / 60 / 68% at channel thresholds of 0.3 / 3 /
  10 km². The scatter plot hugs the 1:1 line above about 10 m³/s.
- The 0.3 km² threshold gives 57% as well, so 1 km² is a reasonable default without much
  sensitivity.

**Lakes diverge by a factor of 3.5–5.6** (median). Accumulation runs lake water down a single
flood-tree path, while the sim spreads it across the surface. Across each lake's boundary, though,
they agree:

| seed 0 lake | cells | sim out | routed out | sim/routed |
|---|---|---|---|---|
| 30 | 399 | 482 | 450 | 1.07 |
| 7 | 46 | 1521 | 900 | 1.69 |
| 4, 86, 36 | 43, 34, 32 | — | — | 1.014, 1.004, 0.999 |

- "Out" here is *gross*, Σ max(outflow, 0) across the boundary. The sim's water can leave and
  re-enter along a ragged rim and is counted each time, so sim/routed sits ≥ 1 on large,
  irregular lakes.
- Basin 7 at 1.69 is a lake threaded by the main river. Its sim water crosses its rim several
  times.
- The tier-1 test therefore uses a smooth Gaussian dent, where it agrees to about 1.3%. The test
  allows 3%.

## Transient: dry start, seed 0

| t | sim to ocean / rain | channels median \|lr\| | lake 30 out | lake 7 out (routed 900) |
|---|---|---|---|---|
| 24 h | 0.55 | 0.050 | 0 | 0 |
| 240 h | 0.79 | 0.038 | 0 | 557 |
| 2011 h (steady) | 1.00 | 0.035 | 482 | 1521 |

- The dry start's eventual steady state, about 84 simulated days, matches the prefilled run's
  table exactly.
- At 240 h the ratio map shows the rivers below still-filling basins in blue (the sim carries
  less than accumulation). That's the divergence §8 called "the interesting visualisation":

![dry start, 240 h](images/step-9-panels-dry240h.png)

## Per-catchment steady state (§8 candidate 4)

This is seed 0, prefilled: |rain in − net out| / rain in per catchment (instantaneous), against the
global ~1 h mass criterion.

![catchment balance](images/step-9-catchment-balance.png)

- **The global criterion hides a laggard.** Catchment 1 holds the big lake (basin 30). It crosses
  1e-3 at 152 h, while the global mass criterion crosses at 120.5 h, when `--until-steady` would
  stop.
- At that point catchment 1 is still at 4.0e-3.
- The other nine catchments all crossed 1e-3 by 30 h, and are at ≤ 4e-6 by 60 h.
- This is the "blind to small regions" weakness §8 notes for candidate 2. Here, though, it's a
  large region dominated by one slow lake.
- **I'm not proposing to change the stop criterion.** That's your call; the curve is now available
  to judge it.

## Viewer

![viewer: accumulation overlay + catchments, frame 300](images/step-9-viewer-modes.png)

- **Accumulation overlay:** on the default light terrain, RdBu's white centre made agreeing
  channels vanish, so I switched to matplotlib's dark-centred `berlin` map.
  - Agreeing channels now read as dark lines, sim > a as salmon/red, and sim < a as blue.
  - Lakes are always drawn opaque.
- **Catchments:** the terrain is recoloured in the same tab10 order as the script's map, with
  numbered outlet labels and a colour-keyed per-catchment imbalance readout.
- **Both are checkboxes,** since VTK claims the `a` key. Both can be on at once (as above).
- **Screenshots verified. The interactive toggling needs your hands-on check.**

## Timing

| N | flood tree | build_accumulation (total) | compare_frame (per viewer frame) |
|---|---|---|---|
| 14k | 0.04 s | 0.05 s | 3.3 ms |
| 55k | 0.15 s | 0.19 s | 14 ms |

- `spsolve_triangular` takes 2 ms at 55k, so the numba fallback isn't needed.
- `accumulation_compare --timeseries` over 1,770 frames takes about 8 s at 14k.

## Code review

An independent agent ran the built-in `/code-review` skill at high effort on the step-9 diff
(`de19072...step-9-accumulation`, which excludes the unrelated docs commit). **It found no bugs.**

It confirmed:
- parents pop before children, and reversed pop order is a valid order for the triangular solve
- ties are deterministic
- the routing, the solve and the catchment renumbering are correct
- the discharge sign convention is applied correctly everywhere
- no trajectory, cache-key or run-key change
- PyVista stays within `viz/` and the scripts

It raised 8 nits, verified as follows.

**Fixed (mechanical):**

| finding | fix |
|---|---|
| `plot_panels`: zero flow gave log10 = −inf, which `nan_to_num` turned into −1.8e308 and gouraud smeared over neighbouring triangles. This hit dry-start runs: confirmed on the 24 h dry frame. | The log panels blank it. The ratio panel clips it to −1, the extreme "sim < a". |
| The `flood_tree` docstring said "seeds first", which is false for seeds at different levels. Reproduced. | Docstring corrected. No caller relied on it. |
| The `catchment_balance` docstring claimed rain − net_out *is* the storage change. It is only exact at steady state: q is before the limiter and the rain excludes the onset ramp. | Docstring corrected. |
| Two wrong comments in `accumulation_compare.py` (`masked`, and the "first vertex" colour). | Corrected. |
| The "rest" row printed 0/0 with ≤ 10 catchments. | The row is skipped then. |
| Missing docstrings on five script functions. | Added. |
| `view_run` built the analysis unconditionally, so any failure in it would stop a plain replay. | It now catches `ValueError` and runs without the two checkboxes. No change for valid inputs. |

**Your decision: one shared catchment-map colour rule.** The viewer and the script used to colour
the map differently: the viewer painted active vertices below sea level (endorheic basin floors)
in seabed colour, and the two ocean shades differed. Now both use the rule in `viz/colors.py`:
- every active vertex takes its catchment's colour, since even an endorheic floor belongs to one
- only the ocean is `SEABED_COLOR`

**The branch was also rebased onto `main`.** It had been cut from `docs-simulation-scheme`, so
that docs commit now merges separately.

After the fixes, all 164 tests pass. The viewer screenshot is byte-identical, and the dry-start
panels were regenerated (the image above is the fixed version).
