# Build Step 8 QA: real terrain (ridged fBm × dome × envelope)

Branch `step-8-terrain`. M2, R = 25 km, default r = 300 m (N = 13,996) unless stated.
All numbers come from `scripts/terrain_stats.py`, `hydro_run.py`, `kmax_sweep.py` and
`view_run.py --screenshot`.

## What landed

- **`terrain/noise.py`:** vectorised 2D Perlin noise at arbitrary points.
  - random-angle gradients
  - a random rotation and offset per octave
  - plain fBm and ridged fBm with an analytic [0, 1] normalisation, so evaluation is pointwise
- **Generator `ridged`:** f = (1 − dome)·ridged + dome·(1 − ρ), under the envelope, with the
  coastline warped by a 2-octave fBm at 0.4 R. The warp tapers to 0 between `envelope_outer` and
  the ring, so the ring bed stays exactly −ring_depth.
- **TerrainConfig:** `base_wavelength`, `octaves`, `persistence`, `ridge_weight`, `dome` and
  `coast_warp` were added. Every terrain key changed, so all Step 7 runs are orphaned.
- **`diagnostics/depressions.py`:** priority flood plus basin labels. `kmax_sweep.py` now uses
  it and reports per-lake results; it takes the terrain flags and `--prefill`.
- **`HydroConfig.prefill`** (you chose this in QA): optionally start with every closed depression
  full to its spill level. Default False keeps the dry start.
- **`scripts/terrain_stats.py`**
- **Viewer:**
  - arrow-key scrubbing: Left/Right, Shift for ×10, Home/End
  - `view_run.py --until-steady`
  - `H_LO` 1 mm → 3 cm (your choice)
- **CLI:** bool config fields get `--x/--no-x` flags. Previously `type=bool` would have parsed
  "False" as True.

## Terrain

![renders](images/step-8-terrain-montage.png)

Top row: dome 0 / 0.3 / 0.5. Middle row: coast_warp 0.08 / 0.15 / 0.25. Bottom row: seeds 1–3 at
the defaults.

### Dome sweep (seeds 0 / 1 / 2)

| dome | basins | basin area % land | volume km³ | fill time (yr), lo–hi |
|---|---|---|---|---|
| 0 | 93 / 60 / 80 | 12–16 | 6.0 / 8.9 / 13.1 | 0.05–0.67 |
| 0.15 | 91 / 62 / 76 | 11–12 | 4.5 / 6.0 / 6.4 | 0.04–0.43 |
| **0.3** | 85 / 60 / 69 | 9–12 | 3.1 / 4.9 / 2.6 | 0.02–0.34 |
| 0.5 | 75 / 74 / 63 | 5–7 | 1.6 / 1.1 / 0.5 | 0.004–0.19 |

In the fill-time column, lo assumes every drop of land rain reaches a basin, and hi assumes only
rain falling on the basins themselves does.

### Other parameters (seed 0 / 1 / 2, other fields at the defaults)

- **base_wavelength** 8 / 15 / 25 km: 113–144 / 60–85 / 37–46 basins, volume 9–14 / 2.6–4.9 /
  0.2–0.4 km³. At 8 km the finest octave is 0.83 × 2r, past Nyquist.
- **octaves** 3 / 5 / 6: 15–21 / 60–85 / 73–114 basins, with almost the same volume. Fine
  octaves add small pits, not storage.
- **persistence** 0.4 / 0.5 / 0.6: 29–43 / 60–85 / 110–128 basins.
- **ridge_weight** 0 → 1 changes little in these statistics: 96–103 → 55–78 basins.
- **coast_warp** 0 / 0.08 / 0.15 / 0.25: coast length 1.01 / 1.01–1.02 / 1.03–1.05 /
  1.09–1.11 × the circle of equal area.
  - 0.25 starts to cut narrow necks and inlets.
  - I proposed **0.15** and adopted it as the default. It is still pending your sign-off in
    DECISIONS §6.
- **Peak / relief** is 0.84–0.98: the analytic normalisation leaves a little headroom. Land is
  about 70–73% of the disc.

### Other checks

- **Anisotropy** of the gradient direction, max/min over 12 bins:
  - 1.3–1.9 on the island
  - single-octave Perlin over 100 × 100 cells: 1.27, with the classic 45° bias
  - 5-octave ridged with per-octave rotation over the same large domain: 1.05–1.12

  So the per-octave rotation works, and the island's spread comes from sampling: only about
  3 base wavelengths fit across it. There are no visible grid artefacts in the renders.
- **Mesh resolution** (55k, r = 150): about 2× the basin count (140–176) at the same volume
  (3.0–4.6 km³). The finer mesh resolves more tiny pits, and the storage has converged.
- **Generation time:** 6 ms at 14k, 33–36 ms at 55k.

## Hydrology on real terrain (10 mm/hr, K_max 5,000)

### Dry start, 240 h cap, seed 0

| dome | mass imbalance at 1 / 2 / 4 / 6 / 8 / 10 d | Q_out/Q_in at 10 d |
|---|---|---|
| 0 | 0.54 / 0.49 / 0.48 / 0.48 / 0.47 / 0.47 | 0.53 |
| 0.3 | 0.45 / 0.42 / 0.35 / 0.24 / 0.23 / 0.21 | 0.79 |
| 0.5 | 0.34 / 0.26 / 0.12 / 0.11 / 0.11 / 0.11 | 0.89 |

None of these runs reaches steady state. Q_out rises in steps as basins spill one by one, and the
terrain_stats fill-time estimate predicted this. That finding led to `prefill`.

### Prefill, until steady (mass < 1e-3), seeds 0 / 1 / 2

| seed | steady at | substeps | wall |
|---|---|---|---|
| 0 | 120.5 h | 144,600 | 158 s |
| 1 | 113.8 h | 138,649 | 150 s |
| 2 | 83.3 h | 98,500 | 109 s |

- **Cost:** 1.08–1.11 ms per substep.
- **Mass error:** at most 1e-12 relative.
- **Why it still takes days:** prefilled lakes start exactly at spill level, so each lake must
  rise by the head its throughflow needs. On the large lakes this approach is exponential with a
  time constant of about 20 h.
- **dt:** fixed at about 3 s by the K_max-capped diffusive bound over lakes.

![prefill steady](images/step-8-ridged-prefill-steady.png)

The viewer screenshot at steady state uses H_LO 3 cm. Channels link the lakes down to the coast.
At 1 mm the rain sheet tinted the whole island and hid the channels (screenshots at 1 cm and 3 cm
compared in QA).

## K_max sweep on real terrain (seed 0, prefill, 120 h)

| K_max | substeps/day | t_99.9 | Q_out/Q_in at 120 h | L0 η / tilt (m) | L1 η / tilt (m) | L2 η / tilt (m) |
|---|---|---|---|---|---|---|
| 750 | 4,320 | — | 0.954 | 612.89 / 1.15 | 353.31 / 3.66 | 535.47 / 0.18 |
| **5,000** | 28,800 | 120.0 h | 0.999 | 611.48 / 0.26 | 351.60 / 1.29 | 535.24 / 0.016 |
| 15,000 | 86,112 | 68.2 h | 1.000 | 611.18 / 0.09 | 351.21 / 0.89 | 535.23 / 0.008 |

The lakes are the 3 largest closed basins: 399, 46 and 43 cells.

![kmax ridged](images/step-8-kmax-ridged.png)

- **5,000 against 15,000:** lake levels within 0.30 m (L0) and 0.39 m (L1), with relief around
  1 km. L1, a long throughflow lake, tilts by 1.3 m against 0.9 m.
- **Lower K_max settles more slowly in simulated time:** lakes need more head, so they store more
  water.
  - 15,000 reaches t_99.9 in 68 h against 120 h for 5,000.
  - The wall-time ratio is therefore about 3 × 68/120 ≈ 1.7×, not 3×.
- **Proposal: keep 5,000.** These lake-level errors are what the cap trades for cost, and they are
  small against the relief. If lake levels ever matter more, 15,000 is a reasonable step up.
- **Regression check:** the `cone_lake` 48 h sweep after the per-lake refactor reproduces Step 7
  exactly: η 296.0671, tilt 0.1061, 20,984 substeps/day.

## Viewer

- Arrow keys:
  - Left/Right step one frame, and Shift steps 10.
  - Home and End jump to the first and last frame. On a Mac keyboard they are fn+Left/Right.
  - End re-pins "follow live", and stepping off the head unpins it, as dragging does.
  - pyvista already binds Up/Down to zoom, so those stay.
- `--until-steady` pauses the live run at the first steady frame, with a "steady at frame k, t = …"
  readout. Re-ticking "run" continues past it. In replay it only annotates.
- I verified both with screenshots. **The interactive key handling needs your hands-on check.**

## Code review

An independent agent reviewed `git diff main...step-8-terrain`. It worked by hand and also ran
the built-in `/code-review` skill. Its checks found:
- `_PERLIN_BOUND` is the true maximum
- the hashing wraps correctly for negative coordinates
- priority flood is exact
- the spawned RNG streams are deterministic
- the ring bed is exact
- cache and run keys cover the new fields, with no code-version bump needed because default
  trajectories and existing generators are unchanged
- the bool flags are correct

**Fixed:**

| change | kind | how found |
|---|---|---|
| `initial_h(prefill=True)` raises if an active vertex can't reach the ocean. It used to return `h = inf`. Only hand-built test systems are affected; real meshes are connected. | crash guard | reproduced |
| `TerrainConfig` rejects non-int `octaves`. `2.5` used to fail later in `range()`. | crash guard | reproduced |
| **coast_warp bound and collar docs.** The warp tapers only between `envelope_outer` and the ring, so that band slopes rather than sitting flat at −ring_depth. That contradicted the "flat collar" docs. At 0.15 it reaches about −64 m and is never land. The old bound (< `envelope_inner`, so up to 0.59) let land with cliffs of up to about 570 m form there from about 0.25. | your decision | reproduced |
| One `spill_surface` helper (the ocean pinned at sea level) shared by `initial_h`, `kmax_sweep` and `terrain_stats`. They used two conventions, which agreed only because of the partition rule. A closed-form test was added. | | |
| `terrain_stats`: land is now the active set, the same set as the basin statistics. An empty anisotropy bin gives NaN instead of inf. `--sweep FIELD` with no values is now an error, and an unknown field already was. Numbers in this doc are unchanged. | | |
| `kmax_sweep --prefill` is now `--prefill/--no-prefill`, consistent with the other scripts. | | |
| The noise docstring notes the 256-wavelength period per octave. | | |
| The ring test is renamed, since it checks the ring and not a flat collar. | | |

The coast_warp fix, for your decision:
- You chose to cap it at `MAX_COAST_WARP = 0.2`. There's no land beyond `envelope_outer` up to
  0.175 for seeds 0–2.
- The docs now say only the ring bed is exact.
- The default terrain is unchanged.

**Accepted as is:**
- **Viewer stop rule:** it is checked at construction and fires once. A run that's already steady
  opens paused, which is intended. Re-ticking "run" continues, and the rule isn't re-armed.
- **Viewer cost:** `first_steady` is recomputed per new frame, O(n²) over a run. That's negligible
  at these run lengths, and the same trade-off as Step 7's until-steady.
- **Leftover bool flags:** `terrain_render.py`, `partition_render.py`, `kmax_sweep.py` and
  `terrain_stats.py` still create flags with `type=type(default)`. Nothing breaks, since
  TerrainConfig and PartitionConfig have no bool fields. Handle it if one is ever added.
- **kmax_sweep's HydroConfig:** it builds the config from only K_max, rain and prefill. It's a
  sweep tool, not a general runner.
- **No numpy version floor:** `pyproject.toml` doesn't set one, though `Generator.spawn` needs
  numpy ≥ 1.25. The lockfile pins 2.5.4.
- **Closed-form noise test:** its table maps corners (1,0) and (0,1) to the same gradient. The
  cross-boundary continuity test catches inconsistent corner indexing.

**Tests:** 151 pass, up from 119 on main. The fixes don't touch any trajectory, so the run
numbers above stand. The `cone_lake` regression sweep and the `terrain_stats` table were re-run
after the `spill_surface` change and came out identical.

## Post-review viewer tweaks (your request)

- **Terrain colours:** the `gist_earth` map spanned the whole bed, so land near sea level came out
  teal-blue and read as water. Land now uses the green → tan → brown → white part of matplotlib's
  `terrain` map (0.25–1) over [sea_level, max z], and sub-sea beds a dark slate.
- **Water opacity:** a floor of `ALPHA_MIN = 0.5` applies to any vertex wetter than H_LO, rising to
  1 at H_HI. Opacity is per vertex and interpolated across triangles, so a one-vertex-wide channel
  used to fade out over its neighbours at alpha ≈ 0.1–0.4. 0.7 was also tried; it turned the
  shallow hillslope sheets into a pale wash.
