# Build Step 9: Accumulation diagnostic, module-level plan

## Context

PLAN §6 step 9 is the "Accumulation diagnostic (priority-flood, triangular solve) as a comparison
pipeline". DECISIONS §8 describes it:
- a priority flood gives a depression-free ordering
- that ordering gives a triangular routing matrix, solved once in O(nnz)
- compare the sim's discharge against the accumulation: they should agree in channels and diverge
  sharply in lakes, and that divergence is the visualisation worth having

Step 8 already built the first piece in `hydrosim/diagnostics/depressions.py`: `priority_flood`,
`spill_surface` and `basin_labels`. Step 7 left per-catchment balance (§8 candidate 4) to this
step.

**Your decisions:**
- Routing is MFD weighted by `w_ij·(fill_i − fill_j)`, the solver's own operator. Flats and filled
  lakes follow the flood's parent tree.
- The skip-to-equilibrium toggle is deferred. It stays a documented hook.
- Per-catchment balance is built, as a diagnostic only. `mass` stays the stop criterion.
- The visualisation is a QA script plus a viewer overlay mode.

This step is diagnostic-only:
- no solver, trajectory, cache-key or run-key change
- no `_STEPPER_CODE_VERSION` bump
- nothing persisted

## 1. Flood tree (`hydrosim/diagnostics/depressions.py`)

- **`flood_tree(z, indptr, indices, seeds) -> (fill, order, parent)`** is the same priority flood,
  plus two extra outputs:
  - `order` is the pop order (seeds first). Pop keys never decrease, so `fill_j < fill_i` implies
    j comes before i, and a parent always comes before its child.
  - `parent[i]` is the vertex whose pop set `fill[i]`, or −1 on seeds.
  - Heap entries are `(level, index)` tuples, so ties break deterministically.
- `priority_flood` becomes `flood_tree(...)[0]`. Its fill output must stay bit-identical, because
  prefill (`stepper.initial_h`) uses it. The existing depression tests and a new equality check
  guard that.
- `spill_tree(...)`: the `spill_surface` convention (ocean pinned at sea_level, with bed z
  restored on Dirichlet vertices) applied to `flood_tree`. `spill_surface` delegates to it.

## 2. Accumulation (`hydrosim/diagnostics/accumulation.py`, new)

- **`routing(fill, order, parent, indptr, indices, w, dirichlet) -> Routing`** is a frozen
  dataclass: `(src, dst, frac)` per routed edge, plus `order`.
  - **Active vertex i:** receivers are the neighbours j with `fill_j < fill_i`. The fractions are
    `∝ max(w_ij, 0)·(fill_i − fill_j)`. Since w = L/d, each term is face length × slope, the
    solver's flux with K held constant.
  - **No strictly lower neighbour, or zero total weight:** all of i's flow goes to `parent[i]`.
    This covers lake interiors and exact z ties. Inside a lake the tree converges on the spill
    point.
  - **Dirichlet vertices** are sinks and route nothing.
  - **Invariants:** each active row's `frac` sums to 1, and every edge goes from later to earlier
    in `order`.
- **`accumulate(routing, source) -> a`** solves `(I − Fᵀ) a = source`. F is triangular in
  reverse pop order, so this is one `scipy.sparse.linalg.spsolve_triangular` on the permuted
  matrix.
  - If timing at 55k is poor (more than about 1 s), it becomes a numba loop in topological order
    instead.
  - `source = A·rain` (m³/s) gives the flow through each vertex, and `source = A` gives drainage
    area (m²).
  - `a_i` is everything leaving vertex i: own rain plus all upstream inflow, the same quantity as
    the sim's through-flow (below). Dirichlet entries hold what arrives at each ocean vertex.
- **`catchments(parent, dirichlet) -> labels`:** the root Dirichlet vertex of each vertex's
  parent-tree path, renumbered densely by descending area.
  - The parent of a non-lake vertex is the first neighbour popped, which is its lowest
    neighbour. That's a steepest-descent-like tree.
  - Under MFD, hillslope flow near a catchment divide can split across two catchments, so
    per-catchment balance is exact only in aggregate. I'll note that in the docstring and in QA.
- **`throughflow(problem, h, config) -> O`** is the sim's side, `O_i = Σ_j max(−q_ij, 0)`, the
  outflow from vertex i built from `stepper.discharge` (pre-limiter, m³/s). At steady state,
  `O_i = rain_i A_i + inflow_i`, which is exactly what `a_i` measures.
- **`catchment_balance(problem, h, config, labels, rain) -> (rain_in, q_out)`** per catchment:
  - `rain_in` is the rain over the catchment's active vertices.
  - `q_out` is the net sim flux from those vertices into Dirichlet vertices.
  - It's instantaneous, from one frame.
- **`AccumulationState`** (frozen) bundles `fill`, `routing`, `basin labels`, `catchments` and
  `a`, so the script and the viewer build it once per (terrain, partition, rain):
  - `build_accumulation(problem, rain_m_s)`.

Imports: `diagnostics.accumulation` imports `hydro.stepper`, and stepper imports only
`diagnostics.depressions`, so there's no cycle. Everything is numpy/scipy only.

## 3. Comparison script (`scripts/accumulation_compare.py`, new)

- **Input:** `runs/<key> [--frame k] [--out DIR] [--a-min Q]`.
  - Rebuilds mesh, terrain and partition from `meta["configs"]`.
  - Checks that `partition.key == meta["partition_key"]`.
  - Defaults to the last frame.
- **PNG panels** (`matplotlib` tripcolor on the Delaunay):
  - log10 a
  - log10 O
  - log10(O/a) on a diverging map, masked where `a < a_min`
  - a scatter of O against a, coloured channel / lake / hillslope
- **Table:**
  - **channels** (`a ≥ a_min`, outside basins): median |log10 O/a| and the fraction within 10%
  - **lakes** (basin labels): the same numbers
  - **per lake:** the sim's outflow from the lake set against `a` at its spill point
- **Per-catchment table:** the top 10 catchments and the coastal remainder, with area, rain_in,
  q_out and `|in − out|/in`.
- **Catchment map PNG:**
  - The top 10 catchments are filled in 10 distinct qualitative colours, and the coastal
    remainder is light grey.
  - Each outlet gets a marker, numbered to match its table row.
  - It's drawn under a faint log10 a channel layer, so the rivers show inside their catchments.
- **`--timeseries`:** per-catchment imbalance over every frame for the top catchments. This is
  §8 candidate 4 as a curve, shown next to the global `mass` criterion. Each line uses its
  catchment's map colour, and `mass` is drawn in black.

## 4. Viewer overlay (`hydrosim/viz/viewer.py`, `scripts/view_run.py`)

- **Viewer:** a new optional `overlay: Callable[[int], tuple[np.ndarray, np.ndarray]] | None`
  maps frame k to (a, O), full-mesh arrays. The physics stays out of `viz/`, since view_run
  builds the callable from `build_accumulation` + `throughflow`.
- **An "accumulation" checkbox,** like "run" and "follow live", switches the water mesh's RGBA:
  - The colour is a diverging map of `log10(O/a)`, clipped to ±1: blue where the sim carries
    less than accumulation (filling or storing), red where it carries more.
  - The opacity is a ramp on `log10 a` with the `ALPHA_MIN` floor, so the channel network shows
    and hillslopes fade.
  - Heights stay η, so lakes still read as lakes.
  - The readout adds the channel within-10% fraction for the frame.
  - No letter key, because VTK claims `a` (actor mode) and most other letters.
- **A "catchments" checkbox** recolours the **terrain** surface, not the water:
  - The top 10 catchments are drawn in the same qualitative colours as the script's map, and the
    coastal remainder in grey.
  - The water mesh stays on top as normal, so you can see rivers and lakes inside each catchment.
  - Numbered outlet markers are point labels at the mouths.
  - The readout lists each top catchment's `|in − out|/in` for the current frame, colour-keyed.
  - The labels are static (built once by view_run, passed in as `catchment_labels` and the outlet
    vertices), so toggling only swaps the terrain's scalars. Only the balance readout updates per
    frame.
  - It's independent of the accumulation checkbox, so both can be on together.
- **The colour list lives in one place,** `viz/` (`CATCHMENT_COLORS`), and the script imports it,
  so the map and the viewer can't drift apart.
- **`view_run.py --overlay`** and **`--catchments`** start with each mode on, so `--screenshot`
  can capture them.

## Tests

**Tier 1, acceptance.** PLAN's check is "compare vs discharge", made precise as:
1. **Conservation:** Σ a over Dirichlet vertices = Σ source over active vertices, to roundoff, on
   `ridged` terrain on the conftest mesh. Every unit of rain reaches the ocean exactly once
   through the filled surface.
2. **Steady discharge = accumulation under the sim's own routing.** Run `cone` to steady on a
   conftest mesh. Route with the sim's steady fractions, `frac_ij = q_ij / O_i`, through the same
   `accumulate`. Then `a == O` to the steady residual (tolerance set by the mass < 1e-3 stop).
   This tests the triangular solve against the solver independently of the priority flood.
3. **Agree on channels, diverge in lakes,** on `cone_lake`, prefilled, to steady:
   - The sim's outflow from the lake set matches accumulation at the spill vertex to within 1%.
   - Agreement downstream of the lake is within a tolerance chosen in QA.
   - Inside the lake, the median |log10 O/a| is clearly > 0.

   If the steady runs are too slow on the conftest mesh (budget about 30 s), they share one
   module-scoped fixture, or I shrink t_end and loosen the tolerances, and flag that in QA.

**Tier 2, closed form:**
- `flood_tree` on a hand-built path/grid graph with a dip, a nested dip and a tie: fill, order
  and parent worked out on paper.
- MFD fractions on a 4-neighbour star with known w and fill.
- `accumulate` on a 6-vertex DAG against hand values. It also agrees with a naive
  topological-loop reference, on a branching case where a single-receiver bug would show.

**Tier 3, contracts:**
- `priority_flood` is unchanged by the refactor.
- Routing rows sum to 1 and edges go from later to earlier in `order`.
- Catchment labels cover every active vertex.
- Results are deterministic.

The viewer overlay and the script are glue, checked in manual QA.

## QA (close-out)

1. **Prefilled `ridged` runs, seeds 0–2,** at 14k, to steady: comparison PNGs and tables. Do
   channels agree? Do lakes diverge? What `a_min` separates channels from hillslope?
2. **Dry-start `ridged` at a mid-transient frame:** the divergence shows which basins are still
   filling.
3. **`cone` and `cone_lake`:** sanity baselines.
4. **Catchment time series:** per-catchment imbalance against `mass` on one ridged run. Does the
   global criterion hide a catchment that is still unsteady?
5. **Timing:** `build_accumulation` at 14k and 55k, which decides spsolve against numba, and the
   overlay's cost per frame in the viewer.
6. **Viewer:** screenshots with the overlay and the catchments mode, plus your hands-on check of
   both checkboxes.

## Docs

- **DECISIONS §8:**
  - the accumulation paragraph moves from [deferred] to built, with MFD w·Δfill, the parent tree
    on flats and the throughflow definition
  - candidate 4 gets its status
  - skip-to-equilibrium is explicitly still deferred

  These edits need your sign-off.
- **PLAN §7,** if QA turns up anything provisional.
- **CLAUDE.md:** the `accumulation_compare.py` command, and the `view_run --overlay` checkbox.
- **Notes:** `.claude/notes/step-9-plan.md` (this plan), a pointer in `implementation-plan.md`,
  and `step-9-qa.md` with 2–3 images.

## Out of scope

- the skip-to-equilibrium initial condition (deferred hook)
- single-receiver routing
- non-uniform rain
- per-catchment balance as a stop criterion

## Execution order

1. Save this plan to `.claude/notes/step-9-plan.md`. Branch `step-9-accumulation` off `main`.
2. `flood_tree` / `spill_tree` refactor + tests, checking the depressions tests still pass.
3. `accumulation.py`: routing, accumulate, catchments, throughflow, balance + tier 1–3 tests.
4. `scripts/accumulation_compare.py`.
5. The viewer overlay + `view_run --overlay`.
6. Close out with the `close-out-build-step` skill: QA, review, docs.

## Verification

- `uv run pytest`: the 151 existing tests plus the new ones pass.
- `uv run python scripts/hydro_run.py --generator ridged --prefill --until-steady`, then
  `uv run python scripts/accumulation_compare.py runs/<key> --out …`. In the PNGs the channels are
  near-neutral in the ratio map and the lakes are strongly coloured. The conservation line in the
  table closes to roundoff.
- `uv run python scripts/view_run.py --generator ridged --prefill --replay --overlay --screenshot X.png`:
  the overlay renders.
