# hydrosim — Technical Decisions

Companion to `HYDROSIM_PLAN.md`. Status tags: **[settled]**, **[provisional]** (tune
empirically), **[deferred]**.

---

## 1. Mesh (Tier A)

**Domain [settled]:** disc of radius R (not a square). Uniform circular ring gives uniform
boundary spacing and a convex hull equal to the ring, with no corner special cases.

**Sampling [settled]:** hand-rolled Bridson (scipy's `qmc.PoissonDisk` cannot take pre-placed points).
- Background grid cell size `r/√2`, `k = 30` candidates in annulus `[r, 2r]`.
- **Ring first:** place `n = floor(2πR/r)` points on the circle, insert into the background
  grid, mark active so the interior fills inward. Reject candidates outside the disc.
- Single RNG stream from `mesh_seed`, independent of terrain RNG.
- Pure Python is fine (~1–2 s at N ≈ 3×10⁴) because Tier A is cached.

**Relaxation [settled]:** Lloyd, interior vertices only, **ring pinned**. Use
`scipy.spatial.Voronoi`; interior cells are bounded because the ring encloses them. Iterate
to convergence (stop when mean vertex displacement < ~1% of r, with a max-iteration cap).
Convergence toward hex order is acceptable: a perfect hex lattice is not an anisotropy
concern for the cotangent operator (determined in an earlier design discussion). Expect
grain boundaries and 5/7-valent defects, and a thin disordered collar next to the curved
ring (which lies in the ocean partition).
Log mean displacement per iteration.

**Triangulation [settled]:** build with `scipy.spatial.Delaunay`, wrap the simplices in
`pyvista.PolyData` for rendering. One Delaunay is the single source of truth for Lloyd,
`w_ij`, `A_i`, so they cannot disagree on near-degenerate configurations. No adaptive density.

**Geometry:**
- Edge weight: `w_ij = L_ij / d_ij = (cot α + cot β)/2` (Voronoi face length over
  Delaunay edge length). Computed once.
- Cell area `A_i`: Voronoi cell area. Needed only for active (non-Dirichlet) vertices,
  which excludes hull vertices with unbounded cells.
- Build CSR **once** with the final sparsity pattern; store `w` as a parallel array.

**Cache key:** `(mesh_seed, r, R, lloyd_params)`; persist to `.npz`.

---

## 2. Flow model (Tier D)

**Governing equation [settled]**
```
η_i = z_i + h_i                                    free surface
dh_i/dt = (1/A_i) Σ_j w_ij K_ij (η_j − η_i) + rain_i
```
Units: `w` dimensionless, `K` in m²/s (a diffusivity), `η` in m, `A` in m², `rain` in m/s,
so `dh/dt` is m/s. The η formulation (not h plus a separate bed-slope term) makes a flat
lake over uneven bed give exactly zero flux: well-balanced for free. Test this.

**Edge conductance K [settled form; parameters provisional]**

Manning's law `q = h^(5/3) √S / n` must be written as `q = K·S` to fit a diffusion operator,
so K absorbs one factor of slope:
```
K = h_up^(5/3) / ( n · √max(S, ε) ),      S = |η_i − η_j| / d_ij
```
- Note the `1/√S`: K *shrinks* with slope and *diverges* as S→0 (flat lakes). It is not
  `h^(5/3)/n` alone.
- `h_up`: depth at the **upwind** (higher-η) endpoint. A dry vertex can only receive, never
  donate. One K per edge, so flux is antisymmetric and mass is conserved to roundoff.
- Manning `n` ≈ 0.035, uniform for v1 (spatially varying n is a later hook).
- `ε` is a tiny floor on S solely to avoid division by zero.

**Cap [K_max = 5×10³, confirmed on analytic (step 7) and real (step 8) terrain]:**
hard `K = min(K_Manning, K_max)`, `K_max` a config parameter, **5×10³ m²/s**. The step-7
sweep 750 → 50,000 (`cone_lake`, a spilling 2.5 km lake) converged: lake level within
6 cm of the K_max = 50,000 value, 0.11 m tilt, ~21k substeps per simulated day at
N ≈ 1.4×10⁴. On real terrain (step 8: `ridged`, prefilled, 120 h, 750 / 5,000 / 15,000)
5,000 put lake levels within 0.3–0.4 m of 15,000, on ~1 km relief, with tilt 1.3 m against
0.9 m on a long throughflow lake, at ~29k substeps per day. A lower cap also settles more
slowly in simulated time, because lakes store more head: t_99.9 was 120 h at 5,000 against
68 h at 15,000. So 15,000 costs only ~1.7× the wall time to steady state, and it is the step
up if lake levels ever matter more. A smooth harmonic blend `K_M K_max/(K_M + K_max)` is an option if the kink
matters. Avoid a slope-floor-only regularization: it makes the cap grow with depth, which
stiffens deep lakes.

Tradeoff: capping makes lakes carry throughflow on a small surface tilt `S = q/K_max`
(tilt across a lake ≈ `q·L/K_max`; e.g. ~0.3 m across 5 km at q ≈ 0.3 m²/s for
K_max = 5×10³). ~0.3 m was judged acceptable. Lake leveling time ≈ `L²/K_max`.

**Minimum-depth floor [switchable]:** applied to `h_up` before the Manning power.
```python
def apply_floor(h, h_min, mode):   # "none" | "hard" | "ramp"
    none: h
    hard: where(h > h_min, h, 0)
    ramp: h * smoothstep(h / h_min)      # or h/(h+h_min)-style taper
```
The hard cutoff is expected to produce a visible "shell" artifact in early frames; that
is intentionally kept as an option to be observed. Keep `none` as a debug baseline.
Floor is a numerical safeguard, not a physical necessity.

**Positivity [settled]:** add a flux limiter so a cell cannot export more than it holds in
one step (outflow per step ≤ `h_i A_i / dt`). The advective dt cap largely prevents the
problem; the limiter makes it robust.

---

## 3. Time integration [settled]

**Explicit forward Euler**, global dt, adaptive substeps per frame.

```
dt = min( c · min_i A_i / Σ_j w_ij K_ij,     # diffusive stability (row sums of CSR data)
          Δx / v_max,   v = h^(2/3)√S / n,   # advective / accuracy / positivity
          frame_interval,                    # never exceed the render/record interval
          t_ramp / 10 )                      # only when rain has a sharp onset
```
- `c` is a safety factor (~0.5–0.9). Rule of thumb for 2D Voronoi meshes: `dt ≈ Δx²/(4K)`.
- Recomputed **every step** (K depends on evolving h; the stiffest cell moves).
- The diffusive bound is global: one stiff cell sets dt for the mesh. This is why the
  ocean is partitioned out, and why K_max matters.
- Steep terrain is *less* diffusively stiff but *more* advectively restrictive. Lakes
  (S→0) are the diffusive-stiffness problem; that is the point of K_max.
- Semi-implicit was considered and rejected for v1: it does not improve formal accuracy
  and needs its own front-speed cap (`dt ≲ Δx/v_front`) to keep wet/dry fronts honest.
  Revisit only if benchmarks demand it.

**Assembly:** per step, `csr.data = w * K_edge`. No reallocation, no re-sorting.

---

## 4. Boundary and partition (Tier C)

- **Ring wet, not dry:** ring bed `z` below sea level (≈ −100 to −200 m), η pinned at sea
  level, `h = −z > 0`. Do *not* pin ring to z = 0, h = 0 (K→0, boundary stops conducting).
- **Terrain constraint:** `z` must go negative near the ring.
- **Ocean flood-fill:** from the ring across all vertices with `z < sea_level`; mark all
  Dirichlet (η = sea level). The active domain is the island. Recomputed once per parameter set.
- **Endorheic basins** (below sea level, no ring connection) remain **active** and fill from
  rain. This looks like a bug the first time; it is correct (Dead Sea).
- **Tier C masks, never rebuilds:** keep the full CSR from Tier A; compute an active-edge
  mask (≥1 non-Dirichlet endpoint) and a compact active-vertex index. Edges with both
  endpoints Dirichlet drop out.
- **Initial condition:** dry island (`h = 0`), ring wet and pinned. First frames show
  dry-spreading behavior (floor-dependent).
- Mesh the full disc, always larger than any coastline of interest. Reshaping the island
  means changing terrain or sea level, never retriangulating.

---

## 5. Rain forcing

**Interface [settled]; v1 implements uniform only**
```python
class Rain:
    def prepare(self, x, y, z, A): ...     # once per parameter set; builds self.p
    def rate(self, t):                     # every substep
        return self.R0 * g(t) * self.p     # m/s, shape (n_active,)
```
- Separable: `rain_i(t) = R0 · p_i · g(t)`. Non-separable forcings subclass `rate()`.
- `p` normalized so `Σ A_i p_i / Σ A_i = 1` over active vertices; `R0` is always the
  domain-mean rate. Patterns therefore compare at equal total water.
- `R0` given in mm/hr, converted once to m/s. Reference: ~1 moderate, ~10 heavy, ~50 extreme.
- Temporal `g(t)`: constant, pulse (ramp/hold/decay), or piecewise-linear (`np.interp`);
  evaluated at substep start.
- **Deferred patterns:** orographic `p = max(0, 1 + β(z − z_ref)/Δz)`, smooth random field.
- `p` covers active vertices only; mass-balance diagnostics use the same active set.
- **Sink hook [deferred]:** `rate()` may return negative values, or an optional `loss_i`
  can be added later (evaporation/infiltration). Without a sink, closed basins only fill,
  and equilibration time ≈ basin volume ÷ inflow can be years of simulated time.

---

## 6. Terrain generation (Tier B) [provisional]

Pluggable: terrain is "evaluate a scalar field at the mesh's (x, y)". Own RNG stream.

First candidate: **ridged fBm × dome × radial envelope** (generator `ridged`, build step 8;
the dome is a step-8 addition, below)
- Hand-rolled vectorized gradient noise (works on arbitrary points; most libraries only do
  regular grids).
- Octaves down to Nyquist (≈ 2Δx); about 5 octaves for 50 km / 300 m with a ~15 km base wavelength.
- Ridged: `1 − |n|` per octave, each octave's weight modulated by the previous.
- Envelope: `z = relief · f(x,y) · m(ρ) − depth · (1 − m(ρ))`, `ρ = r/R`, `m` a smoothstep
  from 1 to 0 over ρ ≈ 0.6 → 0.95. Ring ends at `−depth`.
- Coastline irregularity: perturb ρ with low-frequency noise (domain warp).
- Parameters (all Tier B): seed, relief (≤ ~1 km), base wavelength, octaves, persistence,
  ridge weight, coast warp, ring depth.
- **Built in step 8 as:**
  - 2D Perlin noise with random-angle gradients, and a random rotation and offset per octave.
    The rotation suppresses Perlin's 45° bias: the 5-octave anisotropy is 1.05–1.12.
  - Ridged weighting `w_k = (1 − ridge_weight) + ridge_weight · s_{k−1}`, with
    `s = 1 − |n|`.
  - Normalization by the analytic bound Σ a_k, so evaluation is pointwise: z at a vertex
    doesn't depend on the other vertices. The cost is a peak of 0.85–0.98 × relief.
  - Coast warp: a 2-octave fBm at 0.4 R added to ρ. It tapers to 0 between `envelope_outer`
    and the ring, so the ring bed is exactly −depth. The band in between slopes rather than
    sitting flat. `coast_warp ≤ 0.2` keeps land out of that band.
  - Lacunarity is fixed at 2.
- **Dome [added step 8]:** `f = (1 − dome)·ridged + dome·(1 − ρ)`. Pure ridged noise makes
  every large valley an enclosed basin, because the valleys sit at |n|'s extrema. The dome
  tilts the island so that shallower valleys drain to the coast.
- **Defaults** (QA'd at R = 25 km, r = 300 m; `.claude/notes/step-8-qa.md`):

  | parameter | default |
  |---|---|
  | base wavelength | 15 km |
  | octaves | 5 (finest 0.94 km ≈ 3Δx) |
  | persistence | 0.5 |
  | ridge_weight | 0.8 |
  | dome | 0.3 |
  | coast_warp | 0.15 |

  This gives 60–90 closed basins holding 2.6–4.9 km³.
- Known weakness: raw noise is not drainage-aware (many pits, few long rivers). Pits just
  become lakes. Their rain-only fill time is ~1–2 weeks at 10 mm/hr even at dome 0.3. A dry
  start reached mass imbalance 0.21 after 10 simulated days, hence `prefill` (§8). Upgrade paths: domain warp, thermal/stream-power-style smoothing,
  structured generators. None affects other modules.

---

## 7. Recording and viewing [settled]

- **Always-on** recording (config flag to disable).
- Store only `h` per frame (float32), per active vertex. Everything else is derived
  (`η = z + h`, discharge `w K Δη`). `z` and the active-index map are stored **once per
  run**. Every frame is a valid restart checkpoint. If compression is ever needed, store
  depth `h` (not η) in float16; η in float16 would wreck lake flatness.
- Size: ~120 KB/frame at N ≈ 3×10⁴ (1,000 frames ≈ 120 MB).
- **Frame cadence:** fixed *simulated-time* interval (e.g. 10 min), not per substep.
  Adaptive substepping changes wall-clock cost only. For very long runs, coarsen the
  interval or decimate old frames.
- Storage: `np.lib.format.open_memmap`, growing in chunks (or zarr) for open-ended runs.
- Sidecar per-frame scalars: `Q_in`, `Q_out`, total storage, discharge-norm change,
  max |dh/dt|. Plot against the scrub bar.
- Save the full config and code version (git commit) with each run; key the file on a hash
  of the whole parameter set.
- Viewer: PyVista slider over the recorded range; "follow live" pins to the head. Per
  frame, write two arrays into the existing mesh: `z = η`, and depth as a scalar driving
  opacity. Single-threaded: each render tick advances the sim by one recording interval,
  writes the frame, draws it. Thread only if the render loop stutters.

**Water mesh [settled]:** full active domain, permanent, opacity-masked by depth. No
retriangulation, no topology popping; the shoreline advances via opacity ramp, which also
hides mesh-scale jaggedness. Water surface slightly offset above terrain to avoid z-fighting.

---

## 8. Diagnostics

**Steady state [chosen in build step 7: mass balance < 1e-3 over ~1 h]:** the stop criterion
(`hydro_run.py --until-steady`) is candidate 2 below at tol 1e-3. Across six open-basin runs it
fired after the depth field had settled (‖h − h_final‖ ≤ 1e-3 relative) in every one, i.e.
never early (it coincides with "outlet Q settled to 1e-3", which is nearly the same test, so
that is not independent evidence), and it correctly never fires on a closed basin that is
still filling (a run cap applies). Candidates 1 and 3 stay logged as
diagnostics: 3 stopped a slowly filling lake ~130 h early at 1e-3 and spikes as lake edges
flood new cells; 1 was never early but hours late. The original candidates:
1. max |dh/dt|: simple, but dominated by slow lake leveling; noisy.
2. Global mass balance `|Q_in − Q_out| / Q_in`, with `Q_in = Σ A_i rain_i` over active
   vertices. Cheap, physical; blind to small local regions. Also a solver conservation
   check (should close to roundoff).
3. Discharge-field change: relative change of the per-edge discharge norm over a window.
   Best isolates "rivers settled" from "lakes still leveling" under the K cap.
4. Per-catchment balance [built step 9, diagnostic only]: rain in vs the sim's net flux out
   across the catchment's *whole* boundary (coast and divides). Catchments are the flood
   tree's ocean roots, and rivers cross those divides (the sim and MFD alike), so "flux to
   its own outlet" doesn't balance even at steady state; the net boundary flux does, for
   any partition. On `ridged` seed 0 (prefilled) the big-lake catchment reached 1e-3 at
   152 h against the global criterion's 120.5 h (still 4e-3 then): candidate 2 can stop
   with one lake-dominated catchment unsettled. `mass` stays the stop criterion.

Use windows (~1 simulated hour), not single steps. Apply a steady criterion only under
constant forcing; with time-varying rain just display diagnostics. Closed basins may not
reach equilibrium in practical compute.

**Prefilled start [added build step 8, opt-in]:** `HydroConfig.prefill` starts each closed
depression full to its spill level. It uses a priority flood inward from the ocean, pinned at
sea level, giving h = fill − z. Otherwise the start is dry. Prefill is part of the run key.
- On `ridged` terrain, mass < 1e-3 then fires at 83–120 h.
- From a dry start it hadn't fired by 240 h.
- The remaining time is the lakes rising to the head their throughflow needs, about a 20 h
  time constant.
- Prefill is not an equilibrium shortcut for the rivers: those still spin up from dry.

**Accumulation pipeline [built, build step 9; `diagnostics/accumulation.py`]:** a parallel
diagnostic. The skip-to-equilibrium toggle stays **[deferred]**.
- The priority flood from the ocean (pinned at sea level) gives the spill surface, a pop
  order and a parent tree.
- Routing is MFD on the spill surface: each vertex splits over its strictly lower
  neighbours ∝ `w_ij (fill_i − fill_j)`, the solver's two-point flux with K held constant.
  Flats (filled lakes, ties) send everything to their flood parent, so a lake drains
  through its spill point.
- Reverse pop order makes `I − F` triangular: one sparse triangular solve, O(nnz)
  (0.19 s for the whole build at N ≈ 55k).
- The comparison quantity is the sim's per-vertex **through-flow** (total outflow,
  pre-limiter), which at steady state equals what accumulation counts (own rain + inflow).
- Step-9 QA (`ridged`, 3 seeds, steady): channels agree to ~8% median |log ratio|, the
  same as on the channel-free cone, so that is the floor set by MFD's slope-proportional
  split against Manning's `h^{5/3}√S`. Lakes diverge by 3.5–5.6× (median) yet agree
  across their boundary. Mid-transient, rivers below still-filling basins show the sim
  carrying less than accumulation.
- `scripts/accumulation_compare.py` and the viewer's "accumulation" / "catchments"
  checkboxes show it.

---

## 9. Benchmarks and sweeps (empirical tasks)

- Per-step cost vs N (decides numpy vs `numba`; rule of thumb: add `numba` to the inner
  step if steps cost more than a few ms).
- K_max sweep (750 → 50,000): lake levels, outflow hydrographs, dt, wall time.
- Floor mode comparison (none / hard / ramp).
- Steady-state criteria comparison.
- Mesh quality and anisotropy report across Lloyd iterations.

Reference scales at Δx = 300 m (N ≈ 3×10⁴), advective limit ≈ 30 s for river-scale flow:

| K_max (m²/s) | dt | steps per simulated day |
|---|---|---|
| 750 | ~30 s | ~3k |
| 5,000 | ~4.5 s | ~19k |
| 50,000 | ~0.45 s | ~190k |

(Order-of-magnitude estimates; verify by benchmark.)

---

## 10. Corrections to earlier notes

- `K = h^(5/3)/(n√S)`, not `h^(5/3)/n`: earlier notes dropped the slope factor.
- Explicit diffusive limit is ≈ `Δx²/(4K)` in 2D, not `Δx²/(2K)`.
- The "Σ A_i = domain area" check must account for unbounded ring cells (clip or exclude a collar).
- Lloyd to convergence is acceptable; the hex-lattice anisotropy concern was dropped.
