# Build Step 3: Tier C partition + Dirichlet-mask visualization — module-level plan

## Context

`HYDROSIM_PLAN.md` §6 step 3 is "Tier C partition + Dirichlet-mask visualization. Cheap, catches
many bugs." It implements DECISIONS §4. Starting from the ring, flood-fill every vertex with
z < sea level and mark that ocean Dirichlet (η pinned at sea level). Endorheic basins below sea
level that don't connect to the ring stay **active**. Tier C **masks the Tier A CSR and never
rebuilds it**: it produces an active-edge mask and a compact active-vertex index. The output is
the frozen `PartitionState` that Tier D (Step 4) consumes.

Scope decisions agreed with the user before planning:
- **Endorheic case:** add a second analytic Tier B generator, `cone_pit`. It is the cone plus one
  smooth off-centre pit that dips below sea level. It can be rendered for QA, and Step 4's
  lake-fill and well-balanced checks can reuse it.
- **Caching:** key only, with no `.npz`. `partition_key` inherits the terrain key, so Tier D and
  recording can key on it, but the partition is recomputed on every call (it takes
  milliseconds).
- **Flood-fill:** `scipy.sparse.csgraph.connected_components` on the subgraph of vertices with
  z < sea level. This is a generic graph library, not a hydrology one.

## Files

**`hydrosim/config.py`**: add a frozen `PartitionConfig` with one field,
`sea_level: float = 0.0` (m).
- No validation in `__post_init__`. The checks that matter (ring wet, island non-empty) need the
  terrain, so they live in `build_partition`.

**`hydrosim/terrain/generators.py`**: add `cone_pit` and register it in `GENERATORS`.
- Shape: `f = (1 − ρ) − 0.9 · exp(−d² / (2σ²))`. Here `d` is the distance from (0.3R, 0) in units
  of R, and σ = 0.06.
- The pit sits inside `f`, before `apply_envelope`, so the collar stays exactly `−ring_depth`.
- Pit-bottom z = `relief · (0.7 − 0.9) = −0.2 · relief` (−200 m at the defaults), well inside the
  land mass. The coast is at ρ ≈ 0.79. The pit is 5σ from the centre and about 8σ from the
  coast, so the depression is closed. (This was corrected in code review; the original text said
  "5σ from both".)
- The pit geometry is fixed as module constants rather than `TerrainConfig` fields. This is a
  QA/test fixture terrain, and fields would add cone-irrelevant knobs to every Tier B key.
- `_TERRAIN_CODE_VERSION` is **not** bumped. The cone's output doesn't change, and the new name
  can't collide with existing cache entries.

**`hydrosim/hydro/partition.py`** (new; holds the logic and the state, mirroring the
`terrain/state.py` pattern):
- `ocean_mask(indptr, indices, z, sea_level, seeds) -> bool (N,)`: a pure function.
  - Build the adjacency `csr_matrix` from the Tier A pattern, restrict it to `wet = z < sea_level`
    (strict, per DECISIONS §4), and run `connected_components(directed=False)`.
  - Ocean = the components that contain a wet seed.
  - Separating this from the state wrapper means it can be tested on a hand-built graph.
- Frozen `PartitionState`:
  - `config`, `key`
  - `dirichlet: bool (N,)`, the ocean, ring included
  - `active_idx: int (n_active,)`, ascending full-mesh indices of the non-Dirichlet vertices
  - `full_to_active: int (N,)`, set to −1 on Dirichlet vertices
  - `active_edge_mask: bool (nnz,)`, parallel to the CSR `indices`; True where at least one
    endpoint is active, per §4
- `partition_key(terrain, config) = cache.tier_key(terrain_key=terrain.key, **asdict(config))`.
  The mesh key is inherited through the terrain key.
- `build_partition(mesh, terrain, config) -> PartitionState`. Its checks:
  - Every ring vertex must satisfy `z < sea_level`, i.e. the ring is wet (§4). Otherwise it raises
    `ValueError` naming `sea_level` and `ring_depth`.
  - There must be at least one active vertex. Otherwise it raises `ValueError`, because the whole
    domain is ocean.
  - It asserts `mesh.interior_mask[active_idx].all()`. Active cells must have a finite `A_i`
    (DECISIONS §1). This holds automatically once the ring is Dirichlet, but Tier D would divide by
    NaN if it ever broke.

**`scripts/partition_render.py`** (new; follows the argparse and `--output` pattern of
`terrain_render.py`, including the PyVista exception for QA scripts):
- Mesh flags, plus terrain flags generated from the `TerrainConfig` fields (the same loop as
  `terrain_render.py`), plus `--sea-level`.
- Top view with each vertex coloured by category:
  - ocean Dirichlet
  - active land (z ≥ sea level)
  - **endorheic active** (z < sea level but active), in a distinct, loud colour
- Overlays:
  - the z = sea_level contour
  - ring vertices
  - the **Dirichlet-coupling edges** (active edges with exactly one Dirichlet endpoint), drawn as
    lines. These are where outflow will leave the domain in Step 4, so a gap or a stray edge there
    is exactly the bug this step exists to catch.
- Prints counts: N, Dirichlet, active, endorheic, coupling edges.

## Tests: `tests/test_partition.py`

Fixtures follow `test_terrain.py`: a module-scoped mesh built in its own temp CWD (R = 1000,
r = 50), plus an autouse chdir for the terrain cache.

**Tier 1, acceptance (the concrete Step 3 checks):**
1. **Cone ocean = everything below sea level.** The cone is monotone with no pits, so
   `dirichlet == (z < sea_level)` exactly, and the ring ⊆ Dirichlet. Checked at sea_level 0 and
   +200 m.
2. **Endorheic basin stays active** (`cone_pit`):
   - the pit-centre vertex has z < sea level and is active
   - the set {z < sea level, active} is non-empty and lies entirely within the pit's radius
   - every other vertex with z < sea level is Dirichlet
3. **Masks are consistent:**
   - `full_to_active[active_idx] == arange(n_active)`
   - `full_to_active[dirichlet] == −1`
   - `active_edge_mask == ~dirichlet[row] | ~dirichlet[col]`
   - every active vertex has `interior_mask` True
4. **Key inheritance:** the key changes with `sea_level`, with a terrain field and with the mesh
   config, and is identical for identical inputs.

**Tier 2, closed form:**
- `ocean_mask` on a hand-built 5-vertex chain 0–1–2–3–4 with seed {0}:
  - z = [−1, −1, 1, −1, −1] gives ocean {0, 1}; 3 and 4 are endorheic
  - z[2] = 0 exactly is still a barrier (strict <)
  - z[2] = −0.5 gives all of them
- `cone_pit` at the pit centre gives exactly `−0.2 · relief`, and at ρ = 1 gives `−ring_depth`.

**Tier 3, contract:**
- `sea_level ≤ −ring_depth` (dry ring) raises `ValueError`.
- `sea_level > relief` (all ocean) raises `ValueError`.

## Out of scope

The solver, rain and K belong to Step 4 onward. `viz/` is Step 6. No `pipeline.py`. Tier C isn't
persisted to disk.

## Execution order (after approval)

1. Copy this plan to `.claude/notes/step-3-plan.md` and add a pointer to it in the roadmap in
   `implementation-plan.md`.
2. Branch `step-3-partition` off `main`.
3. Implement in this order, committing at each step: config → `cone_pit` (with its tier-2 test) →
   `partition.py` → `tests/test_partition.py` → `partition_render.py`.
4. Close out with the `close-out-build-step` skill.

## Verification

- `uv run pytest` passes: everything from Steps 1 and 2, plus the new partition tests.
- `uv run python scripts/partition_render.py --generator cone_pit --output ...` at R = 25 km:
  - the coupling-edge ring is unbroken along the coast
  - the pit is coloured endorheic, not ocean
  - there are no stray Dirichlet vertices inland
- Manual QA sweep:
  - sea_level ∈ {−100, 0, 200, 500} m on both generators. At high sea level the pit merges into
    the sea or drowns, and the island shrinks.
  - R ∈ {5, 25, 50} km.
  - 2–3 mesh seeds.
  - Time `build_partition` at 50 km.
