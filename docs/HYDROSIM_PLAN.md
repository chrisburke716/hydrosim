# hydrosim — Master Plan

Entry point for implementation planning. Read this first, then `HYDROSIM_DECISIONS.md`
for the numerical and algorithmic detail behind each choice.

## 1. What this is

A personal, local-only Python project: procedural terrain generation plus a physically
motivated simulation of rivers and lakes forming as rain falls on an island. The goal is
to **watch the transient** (water spreading, basins filling, rivers organizing) and scrub
back through it, not just see a final steady state.

- Scope for v1: **tier-1 parametric interactivity.** Adjust parameters, rerun, inspect
  and scrub the result. Not live manipulation of terrain.
- No sharing or deployment. Long-term "someday" idea (entities that influence the
  environment, i.e. a game) is **not designed for**; do not add hooks for it.
- Owner background: physics and scientific computing; strong in Python and geometry.
  Visualization is the weaker area, so keep viz simple and well-contained.

## 2. Design values (use these to break ties)

1. **Physical correctness of the transient over speed.** No warm starts by default, no
   local timestepping, no over-relaxation, no large implicit steps that distort the path
   to equilibrium. One honest global timestep.
2. **Hand-rolled hydrology.** No hydrology libraries (e.g. not `richdem`).
3. **Headless solver.** The solver depends only on numpy/scipy. PyVista is confined to
   `mesh/triangulate.py` and `viz/`.
4. **Decisions by dependency order.** Structural choices are settled; remaining items are
   numerical and are meant to be tuned empirically.
5. **Physical units (SI).** Real-world quantities throughout (m, s, m²/s, mm/hr at the
   config boundary).

## 3. Architecture in one page

**Mesh:** irregular triangular mesh on a **disc**. Uniform Poisson-disk sampling
(hand-rolled Bridson) + Lloyd relaxation with the outer ring pinned; Delaunay
triangulation. Chosen to avoid the 45°/90° directional artifacts of D8-style flow on grids.

**Flow model:** diffusive-wave finite volume on the Voronoi dual of the Delaunay
triangulation, two-point flux with cotangent weights. Quantities live on **vertices**;
Voronoi cells are control volumes. Lakes are *emergent* (flat free surface = zero
gradient); no priority-flood in the main loop.

**Domain/ocean:** the ring is mesh geometry, seeded below sea level, Dirichlet on free
surface η. The coastline is an emergent contour of z = sea level, never mesh geometry.
Ocean cells connected to the ring are flood-filled and removed from the active solve.
Closed basins below sea level stay active (endorheic; they fill from rain).

**Caching, four tiers** (frozen dataclass state objects at boundaries; keys inherited
so invalidation is automatic):

| Tier | Contents | Invalidated by |
|---|---|---|
| A · Mesh | ring, Poisson-disk, Lloyd, Delaunay, adjacency, CSR pattern, `w_ij`, `A_i` | resolution, domain size, mesh seed |
| B · Terrain | `z` per vertex | terrain seed/params |
| C · Partition | ocean flood-fill, Dirichlet mask, active index, active edge mask | sea level or any B change |
| D · Solve | explicit diffusive-wave iteration | rain, K params, or any above |

Separate RNG streams for mesh and terrain, so different terrain generators can be compared
on identical geometry.

**Output:** always-on recording of per-frame state, with a viewer that scrubs through
recorded frames or follows the live head.

## 4. Repository layout

```
hydrosim/
  mesh/          # Tier A: ring, poisson, lloyd, triangulate (only PyVista touchpoint here), geometry (w_ij, A_i)
  terrain/       # Tier B: noise, envelope, generators (pluggable: z = f(x, y))
  hydro/         # Tier C+D: partition, conductance (K), rain, stepper
  diagnostics/   # mass balance, discharge change, quality metrics, (later) accumulation
  viz/           # PyVista rendering, sliders, scrub; the only other PyVista touchpoint
  cache.py       # tier keys, .npz persistence
  config.py      # all parameters (dataclasses), unit conversion at the boundary
  record.py      # frame recording / replay
tests/
```

`pipeline.py` is **deliberately deferred.** Use direct scripts for orchestration until
more than one consumer needs shared wiring.

Architectural seams to preserve:
- PyVista only in `mesh/triangulate.py` and `viz/`.
- Frozen dataclasses at tier boundaries.
- Sparsity pattern and geometric weights (Tier A) strictly separated from per-step
  coefficient evaluation (Tier D). Solver logic must not drift into assembly.

## 5. Scale targets

- Domain: 10–100 km across (default 50 km). Relief up to ~1 km.
- Spacing Δx ≈ 200–500 m, so N ≈ 10⁴–6×10⁴ vertices.
- Cost scales roughly as N² at fixed playback speed (dt ∝ Δx², steps cost O(N)).
- Start pure numpy; move the inner step to `numba` only if benchmarked step cost demands it.

## 6. Build order and acceptance checks

Each step has a concrete "done" test. Do not proceed until it passes.

1. **Tier A standalone.** Ring + Bridson + Lloyd + Delaunay + `w_ij`, `A_i`.
   - Operator annihilates constants (row sums of weighted Laplacian ≈ 0).
   - Σ A_i over interior cells ≈ domain area minus a ring collar (ring cells are
     unbounded; clip them or exclude them).
   - Quality report: valence histogram, min triangle angle, `A_i` max/min ratio,
     edge-direction histogram, Lloyd mean-displacement per iteration.
2. **Analytic terrain** (radial cone, negative near ring) to exercise B and C.
3. **Tier C partition + Dirichlet-mask visualization.** Cheap, catches many bugs.
4. **Diffusive-wave loop, constant K.** Watch it fill a cone. Checks:
   - Mass conservation to roundoff (rain in = storage change + outflow through Dirichlet edges).
   - Well-balanced: a flat free surface over varying bed produces exactly zero flux.
5. **Depth-dependent (Manning) K, upwinding, floor modes, K_max cap, flux limiter.**
6. **Recording + scrub viewer.**
7. **Benchmark per-step cost** (decides numpy vs `numba`); sweep K_max; compare steady-state criteria.
8. **Real terrain generation** (ridged fBm × envelope).
9. **Accumulation diagnostic** (priority-flood, triangular solve) as a comparison pipeline.

## 7. Provisional or empirical (do not over-engineer)

- K_max (5×10³ m²/s, confirmed by the step-7 and step-8 sweeps on analytic and real terrain)
  and floor mode (not distinguishable under uniform rain, step 5).
- Steady-state criterion: chosen in step 7, global mass balance < 1e-3 over ~1 h (DECISIONS §8).
- Terrain generator: first candidate only (`ridged`, step 8: ridged fBm × dome × envelope);
  will be revisited. Lake-rich terrain needs `prefill` to reach steady state in days.
- Closed-basin sink (evaporation/infiltration): hook left in, not built.
- Rain patterns beyond uniform: interface supports them, **v1 implements uniform only.**

## 8. Working agreements for Claude Code

- Plan before coding; propose the module-level plan for each build step and wait for sign-off.
- Ask before deviating from any decision in this doc or `HYDROSIM_DECISIONS.md`. If an
  implementation finding contradicts a decision, surface it rather than silently adapting.
- Write tests alongside each step using the acceptance checks above.
- Keep files small and functions pure where possible; state flows through the frozen
  dataclasses.
- Prefer clarity over cleverness; numerical code should be readable against the equations.
