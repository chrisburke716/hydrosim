# Build Step 2: Analytic terrain (Tier B) — module-level plan

## Context

`HYDROSIM_PLAN.md` §6 step 2 is "analytic terrain (radial cone, negative near ring) to exercise
B and C". It has two purposes. First, it stands up the Tier B plumbing (config, pluggable
generator interface, frozen state, inherited cache key) with a trivial field, so that the field
can't be the source of any bugs. Second, it gives Step 3 (the Tier C partition) and Step 4 (the
solver filling a cone) a known, predictable bed to work on. Agreed with the user in step 0:

- Step 2 builds **Tier B only**. "Exercise C" is satisfied by Step 3 consuming this terrain.
- `MeshState` gets a small extension so Tier B can inherit the Tier A key. This touches merged
  Step 1 code; it was explicitly approved.
- `TerrainConfig` is generic, with a generator selector and seed, so Step 8 slots in without a
  redesign. The cone ignores the RNG.
- Terrain goes through `cache.load_or_build` even though a cone is cheap, because exercising
  the plumbing is the point of the step.
- The QA render is a **new** script, `scripts/terrain_render.py`.

## Cone shape: reuse the Step 8 envelope

The cone is built from the same envelope the real generator will use
(`HYDROSIM_DECISIONS.md` §6): `z = relief · f(ρ) · m(ρ) − ring_depth · (1 − m(ρ))`, where
ρ = r/R and `m` is a smoothstep from 1 down to 0 over `[envelope_inner, envelope_outer]`
(default 0.6 → 0.95). The cone uses `f = 1 − ρ` in place of ridged fBm. Consequences:

- At the centre, z = `relief`. For ρ ≥ 0.95, z = `−ring_depth` exactly, which gives a flat wet
  collar around the ring as §4 requires (ring bed around −100 to −200 m).
- z is monotone non-increasing in ρ. Both terms decrease as ρ grows, so the field has no pits.
  That keeps Step 3/4 behaviour easy to predict.
- The coastline (z = 0) emerges between 0.6 and 0.95; it isn't a parameter. This matches §4's
  rule that the coastline is never geometry.
- Step 8 just swaps `f`, so `envelope.py` gets built and tested once, here.

## Files

**`hydrosim/config.py`**: add a frozen `TerrainConfig`. It has no cone-specific fields; every
field is a Tier B parameter from DECISIONS §6:
- `generator: str = "cone"` (registry key)
- `terrain_seed: int = 0`. This is a separate RNG stream from `mesh_seed`; the cone ignores it.
- `relief: float = 1000.0` (m, peak height)
- `ring_depth: float = 150.0` (m; ring bed sits at `−ring_depth`)
- `envelope_inner: float = 0.6`, `envelope_outer: float = 0.95` (fractions of R)
- Step 8 adds its noise fields (wavelength, octaves, …) alongside these.

**`hydrosim/mesh/state.py`** (small Step 1 change):
- Extract the existing inline `tier_key(...)` call into a public `mesh_key(config) -> str`.
- Add `config: MeshConfig` and `key: str` fields to `MeshState`. `build_mesh` is the only
  constructor, so this has no other ripple. Tier B needs `R` (from `config`) and the inherited
  `key`.

**`hydrosim/terrain/envelope.py`**:
- `smoothstep_down(rho, inner, outer) -> ndarray`. Returns 1 for ρ ≤ inner and 0 for ρ ≥ outer,
  with cubic `3t² − 2t³` in between. Validates `0 < inner < outer`.
- `apply_envelope(f, rho, relief, ring_depth, inner, outer) -> z`. This is the DECISIONS §6
  formula.

**`hydrosim/terrain/generators.py`**:
- Generator contract: `(x, y, R, config, rng) -> z`, with x and y in m, z in m, shape `(N,)`,
  and pure apart from `rng`. Matches the plan's "z = f(x, y)" pluggability.
- `cone(...)`: `f = 1 − ρ`, passed through `apply_envelope`.
- `GENERATORS = {"cone": cone}` and `get_generator(name)`, which raises `ValueError` listing the
  valid names.

**`hydrosim/terrain/state.py`** (mirrors `mesh/state.py`):
- Frozen `TerrainState`: `z` per vertex for **all** vertices, ring included, since Tier C needs
  the ring bed. Also `config: TerrainConfig` and `key: str`.
- `terrain_key(mesh, config) = cache.tier_key(mesh_key=mesh.key, **asdict(config))`. This is
  the inheritance: any Tier A change invalidates B.
- `build_terrain(mesh, config) -> TerrainState`. Creates `rng = default_rng(terrain_seed)`,
  evaluates the generator on `mesh.points`, and caches through `cache.load_or_build` under
  `cache/terrain/`. Like the mesh cache, that path is relative to the working directory.

**`scripts/terrain_render.py`** (new; follows `mesh_render.py`'s argparse and `--output`
pattern):
- Takes mesh args (`--seed --r --R`) and terrain args (`--relief --ring-depth
  --envelope-inner --envelope-outer`).
- Builds the mesh and terrain with `build_mesh` and `build_terrain`. Unlike `mesh_render.py`,
  it uses the cached path deliberately, so the render exercises real Tier B loading.
- PyVista surface coloured by z with a colormap diverging at 0, the z = 0 contour overlaid, and
  ring vertices marked. `--view top|oblique`, with `--warp` for vertical exaggeration in
  oblique view.
- `--profile PATH` writes a matplotlib scatter of z against ρ, which is a direct visual check of
  monotonicity and the collar.
- Uses the same documented "QA script" exception to the PyVista-only-in-triangulate/viz rule as
  `mesh_render.py`.

## Tests: `tests/test_terrain.py`

Fixture: a small mesh (R = 1000, r = 50, as in `test_mesh.py`), with `monkeypatch.chdir(tmp_path)`
so the cache tests don't touch the repo's `cache/`.

**Tier 1, acceptance (the concrete Step 2 checks, agreed in step 0):**
1. **Ring below sea level:** `z[:n_ring] < 0` everywhere, and equal to `−ring_depth` because
   the ring sits at ρ = 1 > `envelope_outer`. Sea level is a Tier C parameter that defaults to
   0. Docstring note: this holds for any sea level above `−ring_depth`.
2. **Cone shape:** after sorting vertices by ρ, z is non-increasing (to roundoff), the maximum
   is at the vertex nearest the centre, and z changes sign, so a coastline exists.
3. **Key inheritance:** the terrain key changes when the mesh config changes (with terrain
   config held fixed) and when any terrain field changes. Identical inputs give an identical
   key.

**Tier 2, closed form:** these values are computed by hand, not by re-running the formula.
- `smoothstep_down` at inner and outer gives 1 and 0, the midpoint gives 0.5, and t = 0.25
  gives 0.84375.
- `cone` on hand-placed points (ρ = 0, 0.775 with the defaults, ρ = 1) gives z = relief,
  `relief·0.225·0.5 − ring_depth·0.5`, and `−ring_depth`.

**Tier 3, contract:**
- `build_terrain` round-trips through the cache: the second call loads an array-identical `z`
  without rebuilding.
- An unknown generator name raises `ValueError`.

## Out of scope

Tier C (sea level, flood-fill, masks) is Step 3. Noise and ridged fBm are Step 8. `viz/` is
Step 6. No `pipeline.py`.

## Execution order (after approval)

1. Copy this plan to `.claude/notes/step-2-plan.md` and add a one-line pointer to it in
   `implementation-plan.md`'s roadmap.
2. Branch `step-2-analytic-terrain` off `main`.
3. Implement in this order: `mesh/state.py` change (re-run the existing tests) → config →
   envelope → generators → terrain state → tests → render script. Commit at each step.
4. Close out with the `close-out-build-step` skill.

## Verification

- `uv run pytest`: all Step 1 tests still pass, plus the new terrain tests.
- `uv run python scripts/terrain_render.py --output ...`, both views, plus `--profile`. Check
  that the coastline is a clean circle, the collar is flat and z changes smoothly.
- Manual QA sweep for the close-out:
  - R ∈ {5 km, 25 km, 50 km} with r = 300 m.
  - relief ∈ {100, 1000} m.
  - ring_depth ∈ {100, 200} m.
  - Envelope edges at narrow and wide settings.
  - 2–3 mesh seeds, checked for bias. The terrain seed is a no-op for the cone, which is also
    confirmed.
