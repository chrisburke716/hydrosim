# hydrosim — Implementation roadmap + Build Step 1 module plan

_Written 2026-10-12. Precedes any implementation. Repo scaffolding (`hydrosim/` package
skeleton, `pyproject.toml` via `uv`, `.gitignore`) was already set up in a prior commit on this
branch._

## Context

The architecture, numerics, and build order for this project are already fully settled in
`docs/HYDROSIM_PLAN.md` and `docs/HYDROSIM_DECISIONS.md` (design discussion already happened;
nothing here reopens those decisions). What this note does is bridge "architecture is decided"
to "here is the first concrete set of files to write," per the working agreement in
`CLAUDE.md`: plan the module-level approach for each build step and get sign-off before writing
it.

1. Restates the 9-step build order (`HYDROSIM_PLAN.md` §6) as a roadmap, so later steps have a
   place to slot into.
2. Gives a concrete module-level plan for **Build Step 1 only** (Tier A: mesh) — the first thing
   that actually gets coded.

## Roadmap (restated from `HYDROSIM_PLAN.md` §6)

| # | Step | Primary modules | Acceptance check |
|---|---|---|---|
| 1 | Tier A standalone (mesh) | `mesh/ring,poisson,lloyd,triangulate,geometry`, `config.py`, `cache.py` | operator annihilates constants; Σ`A_i` ≈ domain area minus ring collar; quality report |
| 2 | Analytic terrain (radial cone) | `terrain/` (one hand-written field, not the real generator) | exercises Tier B/C plumbing |
| 3 | Tier C partition + Dirichlet mask viz | `hydro/partition.py` | visual check, cheap bug catcher |
| 4 | Diffusive-wave loop, constant K | `hydro/stepper.py` (K fixed) | mass conservation to roundoff; well-balanced (flat lake ⇒ zero flux) |
| 5 | Depth-dependent (Manning) K | `hydro/conductance.py` (upwinding, floor modes, K_max, flux limiter) | — |
| 6 | Recording + scrub viewer | `record.py`, `viz/` | — |
| 7 | Benchmark per-step cost | — | decides numpy vs numba; K_max sweep |
| 8 | Real terrain generation | `terrain/noise,envelope,generators` (ridged fBm × envelope) | — |
| 9 | Accumulation diagnostic | `diagnostics/` (priority-flood + triangular solve) | compare vs discharge |

Each step still gets its own module-level plan and sign-off before coding, per the working
agreement — this table is just the map. Only Step 1 is detailed below; later steps get their
own plan file:

- Step 2 (analytic terrain): [`step-2-plan.md`](step-2-plan.md)
- Step 3 (Tier C partition): [`step-3-plan.md`](step-3-plan.md)
- Step 4 (diffusive-wave loop, constant K): [`step-4-plan.md`](step-4-plan.md)
- Step 5 (Manning K, floor modes, K_max cap): [`step-5-plan.md`](step-5-plan.md)
- Step 6 (recording + scrub viewer): [`step-6-plan.md`](step-6-plan.md)
- Step 7 (benchmark + numba, K_max sweep, steady-state criteria): [`step-7-plan.md`](step-7-plan.md)
- Step 8 (real terrain: ridged fBm × dome × envelope): [`step-8-plan.md`](step-8-plan.md)
- Step 9 (accumulation diagnostic + catchments): [`step-9-plan.md`](step-9-plan.md)

## Build Step 1: Tier A (mesh) — module-level plan

### New files

**`hydrosim/config.py`**
- `MeshConfig` frozen dataclass: `mesh_seed: int`, `r: float` (target point spacing), `R: float`
  (disc radius), `lloyd_max_iter: int`, `lloyd_tol: float` (fraction of `r`; stop when mean
  displacement drops below this).
- Only mesh-related config for now — `TerrainConfig`/`HydroConfig`/etc. are out of scope until
  their build steps.

**`hydrosim/cache.py`**
- `tier_key(**fields) -> str`: stable hash of the fields that invalidate a tier (for Tier A:
  `mesh_seed, r, R, lloyd_max_iter, lloyd_tol`, per `HYDROSIM_DECISIONS.md` §1 cache key).
- `load_or_build(key, path, builder) -> obj`: if a `.npz` exists at `path`/`key`, load and
  reconstruct; otherwise call `builder()`, persist via `np.savez`, return it.
- Kept generic (not mesh-specific) since Tiers B–D reuse the same mechanism later.

**`hydrosim/mesh/ring.py`**
- `ring_points(R, r) -> (N, 2) ndarray`: `N = floor(2*pi*R / r)` points evenly spaced on the
  circle of radius `R`.

**`hydrosim/mesh/poisson.py`**
- `bridson_poisson_disk(R, r, k, rng, preplaced) -> (M, 2) ndarray`: hand-rolled Bridson's
  algorithm. Background grid cell size `r/sqrt(2)`; `preplaced` (the ring points) seeded into
  the grid and marked active first so the interior fills inward; candidates outside the disc
  of radius `R` rejected. Single `rng` stream passed in (derived from `mesh_seed`), not created
  internally — keeps the mesh RNG stream isolated from terrain's per `HYDROSIM_PLAN.md` §3.

**`hydrosim/mesh/lloyd.py`**
- `lloyd_relax(points, n_ring, max_iter, tol) -> (points, displacement_log)`: iterate
  `scipy.spatial.Voronoi`, move interior points (indices `>= n_ring`, ring assumed first `n_ring`
  rows and pinned) to their bounded cell centroid; stop when mean displacement `< tol * r`, or
  `max_iter` reached. Returns per-iteration mean displacement for the quality report.

**`hydrosim/mesh/triangulate.py`**
- `delaunay(points) -> scipy.spatial.Delaunay`.
- `to_pyvista(points, delaunay) -> pyvista.PolyData`. This file and `viz/` are the only two
  places PyVista may be imported, per the architectural seam in `HYDROSIM_PLAN.md` §4.

**`hydrosim/mesh/geometry.py`**
- `build_csr(delaunay) -> (indptr, indices)`: one Delaunay traversal, builds the sparsity
  pattern once.
- `edge_weights(points, delaunay, csr_pattern) -> ndarray`: `w_ij` per edge via the Voronoi
  face length / Delaunay edge length identity (`HYDROSIM_DECISIONS.md` §1), aligned with the
  CSR pattern as a parallel array.
- `cell_areas(points, delaunay) -> ndarray`: Voronoi cell area `A_i`, defined only for interior
  (bounded-cell) vertices; hull vertices get `nan` or are excluded by a returned mask.

**`hydrosim/mesh/state.py`**
- `MeshState` frozen dataclass: `points`, `n_ring`, `delaunay`, `csr_pattern` (`indptr`,
  `indices`), `w` (edge weights), `A` (cell areas), `interior_mask`. This is the single Tier A
  artifact everything downstream consumes — matches the "frozen dataclass state objects at
  tier boundaries" rule in `HYDROSIM_PLAN.md` §3.
- `build_mesh(config: MeshConfig) -> MeshState`: orchestrates ring → poisson → lloyd →
  triangulate → geometry, wrapped in `cache.load_or_build` keyed by `cache.tier_key(...)` on
  the `MeshConfig` fields.

### Tests — `tests/test_mesh.py`

Encodes the two quantitative acceptance checks from `HYDROSIM_PLAN.md` §6 item 1:
- **Operator annihilates constants**: row sums of the weighted Laplacian (built from `w` and
  `csr_pattern`) are ≈0 to a tight tolerance.
- **Area conservation**: Σ`A_i` over interior cells ≈ domain area, minus an excluded ring
  collar (test clips/excludes the collar explicitly, per the doc's caveat about unbounded ring
  cells).

### Quality report — not a pass/fail test

The doc also calls for a **quality report** (valence histogram, min triangle angle, `A_i`
max/min ratio, edge-direction histogram, Lloyd mean-displacement per iteration) — these are for
human judgment, not assertions. Proposed as a small standalone script,
`scripts/mesh_quality_report.py`, that builds a `MeshState` at a chosen `N` and prints/plots
these metrics. (`pipeline.py` stays deliberately deferred per `HYDROSIM_PLAN.md` §4 — this is
a direct script, not shared orchestration.)

### Explicitly out of scope for Step 1

- Terrain (`terrain/`), partition (`hydro/partition.py`), solver, recording, viz rendering —
  all later steps.
- `pipeline.py` — deferred project-wide until more than one consumer needs shared wiring.

## Verification

- `uv run pytest tests/test_mesh.py` — both acceptance checks pass.
- `uv run python scripts/mesh_quality_report.py` — visual/numeric sanity check of mesh quality,
  reviewed by eye (valence histogram should cluster near 6, min angle shouldn't be degenerate,
  Lloyd displacement should decay toward the `lloyd_tol` stopping point).
