# Build Step 8: Real terrain (ridged fBm × dome × envelope): module-level plan

## Context

PLAN §6 step 8 is "Real terrain generation (ridged fBm × envelope)". It is the first procedural
landscape after the analytic cone / cone_pit / cone_lake. DECISIONS §6 [provisional] specifies:
- hand-rolled vectorised gradient noise evaluated at arbitrary points, with its own RNG stream
- octaves down to ≈ 2Δx
- ridged octaves `1 − |n|`, each weighted by the previous octave
- the existing envelope, with the coastline warped by low-frequency noise

PLAN §6 gives no acceptance invariant for this step, so the tests are tier 2/3 only and QA carries
the weight.

Inherited from Step 7:
- repeat the K_max sweep on real terrain
- maybe raise the viewer's `H_LO`

**Your decisions:**
- **Add a `dome` term.** This deviates from §6. Pure ridged noise makes every large valley an
  enclosed basin.
- **Add `view_run.py --until-steady`.**
- **Add arrow-key scrubbing.** It's a low lift: pyvista `add_key_event` drives the existing
  slider path.

## 1. Noise (`hydrosim/terrain/noise.py`, new)

- **`NoiseTable` (frozen dataclass):** `perm` is a (512,) int array, a 256-entry
  `rng.permutation` repeated twice. `grads` is (256, 2) unit vectors at uniform-random angles.
  Random angles are more isotropic than Perlin's 8–12 fixed directions.
  - `make_table(rng)` draws in a fixed order, so a given seed always gives the same terrain.
- **`gradient_noise(px, py, table) -> n`:** classic 2D Perlin, vectorised over points:
  1. cell corners hashed via `perm`
  2. dot(gradient, offset) at each corner
  3. quintic fade `6t⁵ − 15t⁴ + 10t³` (C² continuous)
  4. bilinear blend
  - The result is divided by its theoretical bound √½, so n ∈ [−1, 1].
  - n = 0 exactly at lattice points. The period is 256 cells, which at the finest octave is still
    much larger than the domain.
- **`octave_transforms(rng, n_octaves)`:** a random rotation angle and offset per octave, drawn
  after the table. They break up lattice-axis alignment and decorrelate the octaves. Ridged noise
  exaggerates grid artefacts, which is why this is needed.
- Everything is numpy-only, and evaluation is pointwise. **No normalisation depends on the mesh**,
  so z at a point doesn't depend on which other points are evaluated with it.

## 2. Generator `ridged` (`hydrosim/terrain/generators.py`)

**Ridged fBm.** With wavelength λ_k = base_wavelength / 2^k, amplitude a_k = persistence^k, and the
point mapped into rotated/offset octave coordinates:
- s_k = 1 − |n_k|
- w_0 = 1, and w_k = (1 − ridge_weight) + ridge_weight · s_{k−1}. This is §6's "modulated by
  the previous octave": valleys stay smooth and ridges get the fine detail.
- f_ridge = Σ a_k w_k s_k / Σ a_k, which lies in [0, 1].

The analytic normalisation keeps evaluation pointwise. The real peak sits somewhat below `relief`,
and QA reports it.

**Dome** (the deviation you chose):
- f = (1 − dome) · f_ridge + dome · (1 − ρ), with unwarped ρ.
- dome = 0 is exactly §6, and dome = 1 is the cone.
- On the slope, a ridged valley stays a closed basin only while its local relief exceeds what the
  dome gradient adds (the same condition as cone_lake's dent). So `dome` directly trades lakes
  against through-drainage.

**Coast warp:**
- ρ' = ρ + coast_warp · n_c · τ(ρ).
- n_c is a 2-octave gradient noise at a fixed wavelength `_COAST_WAVELENGTH_R` (≈ 0.4 R, a module
  constant; changing it needs a `_TERRAIN_CODE_VERSION` bump), drawn from its own table.
- τ = `smoothstep_down(ρ, envelope_outer, 1)`, or 1 when outer = 1 and ρ < 1. It tapers the warp to 0
  at the ring, so the ring bed stays exactly −ring_depth.

**Output:** z = `apply_envelope(f, ρ', …)`, reusing `terrain/envelope.py` unchanged.

## 3. Config (`hydrosim/config.py`, `TerrainConfig`)

**New fields, with defaults chosen in QA:**

| field | default | meaning |
|---|---|---|
| `base_wavelength` | 15,000 m | octave-0 wavelength |
| `octaves` | 5 | number of octaves |
| `persistence` | 0.5 | amplitude ratio per octave |
| `ridge_weight` | 0.8 | [0, 1] |
| `dome` | 0.3 | [0, 1] |
| `coast_warp` | 0.08 | in units of R |

- Lacunarity is fixed at 2 as a module constant, since it isn't in the §6 parameter list.
- **Validation in `__post_init__`:** wavelength > 0, octaves ≥ 1, 0 < persistence ≤ 1,
  ridge_weight and dome in [0, 1], 0 ≤ coast_warp < envelope_inner.
- **Generator default:** `generator` stays `"cone"`, so tests and analytic workflows are untouched.
  Scripts pick the new terrain with `--generator ridged`.

**Side effect:** new fields change every terrain key, including cone's, so existing `cache/terrain`
entries and **every recorded run under `runs/` are orphaned**. That includes the Step 7 K_max and
criteria runs. Their numbers are already in step-7-qa.md, and the cache rebuilds in under a second.
The existing generators don't change, so `_TERRAIN_CODE_VERSION` stays at 1.

**Octaves vs mesh spacing:** the generator never sees r, so `octaves` is explicit.
- `terrain_render.py` prints the finest wavelength against 2r.
- The defaults give 15 → 0.94 km, about 3Δx at r = 300 m.

**Scripts:** hydro_run.py and view_run.py already generate flags from every TerrainConfig field.
kmax_sweep.py currently passes only `--generator`, so it gets the same generated terrain flags.

## 4. Depression diagnostic (`hydrosim/diagnostics/depressions.py`, new)

- **What moves here:** `closed_basins` moves out of `kmax_sweep.py`.
  - `priority_flood(z, indptr, indices, seeds) -> fill` is the spill surface.
  - `basin_labels(fill, z, indptr, indices) -> labels` gives connected components of fill > z, with
    −1 elsewhere.
- **Why:** real terrain has many basins, so QA and the K_max sweep need per-basin stats.
- It's diagnostic-only, the first piece of the step 9 priority-flood pipeline, and stays out of the
  solver path.

## 5. Scripts

- **`scripts/terrain_stats.py` (new)**, for QA tables at a given terrain config, several seeds:
  - z range and peak/relief
  - land fraction
  - coastline length against the circle, as a warp measure
  - finest λ against 2r
  - closed basins: count, total area, volume, largest basin, and a fill-time estimate
    (volume / (rain × land area))
  - gradient-direction histogram anisotropy (max/min bin ratio), to catch lattice artefacts
  - generation time
  - `--sweep FIELD v1 v2 …` makes one row per value.
- **`kmax_sweep.py`:**
  - takes the terrain flags
  - the lake metrics become per-basin: level and tilt of the 3 largest basins that hold water at
    the last frame, instead of the union of all basin cells
  - cone_lake output is unchanged, since it has a single basin
- **`view_run.py --until-steady [--steady-criterion --steady-tol]`:**
  - `Viewer` gains `stop: Callable[[Recording], int | None]`, evaluated after each refresh.
  - When it fires, the live advance pauses (the run checkbox is unset) and "steady at t = …" is shown.
  - `--t-end-hr` stays a cap.
  - view_run builds `stop` from `steady.first_steady`, like hydro_run. The predicate is not stored
    in the run, so the run key is unchanged.
- **Viewer arrow keys:**
  - Left/Right step one frame, and Shift+Left/Right step 10. Down/Up jump to the first/last frame.
    I'll check in QA that VTK's interactor doesn't already claim these keys.
  - The keys reuse the slider path, `_set_slider` + `show_frame`, so stepping off the head unpins
    "follow live" just as dragging does. Up re-follows.
- **Viewer `H_LO`:** decided in QA. If the rain sheet hides channels on real terrain, I'll propose a
  value. It's display only, with no trajectory or key change.

## Tests (tier 2/3; there's no §6 acceptance check)

- **`tests/test_noise.py`:**
  - n = 0 at integer lattice points
  - a hand-built 2-gradient table, with the value at (0.5, 0.5) and at a cell-edge point worked out
    on paper
  - continuity across a cell boundary: values at 1 ± 1e-9 agree
  - |n| ≤ 1 over a dense sample
  - the same seed gives the same table, and different seeds give different ones
- **Ridged closed form:** a stub `gradient_noise` (monkeypatched) returns fixed per-octave
  constants, and 1–2 octaves of f are checked against values worked out on paper for
  ridge_weight 0 and 1. Dome blend endpoints: dome = 1 equals cone's f.
- **Generator contracts** (`tests/test_terrain.py`):
  - ring z == −ring_depth exactly, at the maximum coast_warp
  - deterministic per terrain_seed, and different across seeds
  - **pointwise**: evaluating a subset of points equals the same rows of the full evaluation
  - config validation
- **Pipeline smoke test (tier 3), on a small conftest mesh with a scaled-down wavelength:**
  `build_partition` succeeds on ridged terrain for 3 seeds (wet ring, non-empty land), and a short
  Tier D run conserves mass to roundoff.
- **`depressions.py`:** a hand-built path/grid graph with one dip and one nested dip, with fill
  and labels worked out on paper.
- Viewer key/stop wiring is glue code, so it's checked in manual QA rather than tested.

## QA (close-out)

1. **Renders** with `terrain_render.py`, top and oblique, for 3 seeds at the defaults.
2. **One-at-a-time parameter sweeps** with renders and `terrain_stats` tables: dome 0 / 0.15 / 0.3
   / 0.5, base λ 8 / 15 / 25 km, octaves 3 / 5 / 6, persistence 0.4 / 0.5 / 0.6, ridge_weight
   0 / 0.5 / 1, coast_warp 0 / 0.08 / 0.15.
3. **Default `dome`:** I'll propose it from the closed-basin volume and fill time, as a §6 edit for
   your sign-off.
4. **Hydro runs** at 14k with `--generator ridged`, 10 mm/hr:
   - depth snapshots and a viewer screenshot. Do channels form, and where are the lakes?
   - `--until-steady` with the 240 h cap, recording whether mass < 1e-3 fires
   - 3 seeds briefly
5. **K_max sweep on real terrain:** 750 / 5,000 / 15,000 for 48 h at 14k, giving per-lake tilt and
   cost. Either it confirms 5,000 for §2/PLAN §7, or I propose a change.
6. **Timing:** terrain generation at 55k.
7. **Viewer:** manual check of the arrow keys and `--until-steady`. Decide on `H_LO`.

## Docs

- **DECISIONS §6:** the dome term, the coast-warp taper, the normalisation choice and the chosen
  defaults. These edits need your sign-off.
- **§2:** the K_max outcome. **PLAN §7:** updated accordingly.
- **CLAUDE.md:**
  - add the `terrain_stats.py` command, `view_run --until-steady` and the arrow keys
  - "Pick the analytic terrain" gains `ridged`
  - a note that adding TerrainConfig fields orphans runs
- **Notes:** `.claude/notes/step-8-plan.md`, with a pointer in `implementation-plan.md`, and
  `step-8-qa.md` with 2–3 images.

## Out of scope

- erosion or stream-power smoothing, and domain warp of the ridged field itself (§6 upgrade paths)
- non-uniform rain, and therefore the floor-mode comparison
- accumulation and the triangular solve (step 9)

## Execution order

1. Save the plan to `.claude/notes/`. Branch `step-8-terrain`.
2. `noise.py` + tests.
3. TerrainConfig fields + the `ridged` generator + tests.
4. `depressions.py` + tests, then refactor `kmax_sweep` onto it.
5. `terrain_stats.py`.
6. Viewer arrow keys and `--until-steady`.
7. Close out: QA sweeps, choose defaults, K_max sweep, review, docs.

## Verification

- `uv run pytest`: all 119 existing tests plus the new ones pass.
- `terrain_render.py --generator ridged --output … --view oblique`: ridged texture, an irregular
  coast, a flat collar.
- `terrain_stats.py --generator ridged --sweep dome 0 0.3 0.5`: basin volume falls with dome.
- `hydro_run.py --generator ridged --until-steady`: reports "Steady at …" or the cap.
- `view_run.py --generator ridged --until-steady`: arrow keys scrub, and the live advance pauses
  at steady.
- The cone_lake `kmax_sweep` table reproduces the Step 7 numbers after the refactor (fresh runs,
  since the keys changed).
