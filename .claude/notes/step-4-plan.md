# Build Step 4: Diffusive-wave loop, constant K — module-level plan

## Context

`HYDROSIM_PLAN.md` §6 step 4 is "Diffusive-wave loop, constant K. Watch it fill a cone." It has
two acceptance checks:
- **Mass conservation to roundoff:** rain in = storage change + outflow through the Dirichlet
  edges.
- **Well-balanced:** a flat free surface over a varying bed gives exactly zero flux.

The step implements the DECISIONS §2/§3 explicit forward-Euler finite-volume update on the
Tier A CSR, masked by the Tier C partition. It also implements DECISIONS §5's `Rain` interface
(uniform rain only).

**Deviation agreed with the user.** A literal constant K conducts through dry cells, so a dry
start drives h negative. Step 4 therefore pulls two items forward from Step 5:
- **Upwind dry gating:** K_ij = 0 when the upwind (higher-η) endpoint is dry.
- **The DECISIONS §2 positivity limiter.**

Step 5 keeps Manning K(h, S), the floor modes and the K_max cap. The structure is unchanged: K
stays a per-edge array recomputed each step, so Step 5 replaces the body of one function.

## Design choices (within the settled decisions)

> **Revised during implementation (2026-10-21).** Two findings changed the bullets below. They
> are kept as originally written for the record.
> 1. **The prognostic variable is h, not η** (user decision).
>    - Storing η lost increments below ulp(η) ≈ 1e-13 m at η ≈ 1 km. Mass then closed only to
>      6e-12 relative after 1 hour, and the error grows with step count. The cause was confirmed
>      by scaling the relief: the error fell to 2e-13 at 100 m.
>    - Storing h closes mass to about 1e-14.
>    - The cost is that a general flat η = c is flat only to about 1 ulp. That gives a bounded
>      spurious flux of order w·K·ulp(c), which does not accumulate. A lake at η = 0 stays
>      bit-exact, because z + (−z) = 0 exactly.
>    - The PLAN §6 check "exactly zero flux" therefore reads "zero to roundoff" for general c.
>      Mass conservation was judged the more important invariant.
> 2. **Net inflow uses a row sum of the per-entry differences** w·K·α·(η_j − η_i), via
>    `np.bincount` over the CSR entries, instead of the matvec `C @ η − rowsum(C)·η`. The matvec
>    rounds Σcη and (Σc)·η differently, so it is not zero on a flat surface. The pattern is still
>    Tier A's and is never rebuilt; there is just no `csr_matrix` object.
> 3. **Rain onset ramp, added after code review** (user decision). `HydroConfig.rain_ramp_s`
>    defaults to 600 s and gives g(t) = min(1, t/t_ramp), with `Rain.dt_cap` = t_ramp/10 during
>    the ramp (DECISIONS §3/§5).
>    - Without it, a dry start's infinite diffusive bound made the first substep span the whole
>      first frame.
>    - This supersedes "pulse and piecewise g(t), and the t_ramp bound" in Out of scope below for
>      the ramp. Pulse decay and piecewise g(t) are still deferred.

- **The prognostic variable is η, not h.** The update is `η_i += dt · (net_i / A_i + rain_i)`,
  and z is fixed, so this is the same equation as §2.
  - Storing η makes "flat ⇒ zero flux" exact in floating point. η_j − η_i is exactly 0 when the
    two values are equal. If h were stored instead, z + h could round differently at each vertex.
  - h = η − z is derived. Recording (Step 6) will still store h, per §7.
- **Assembly follows §3.** One `scipy.sparse.csr_matrix` is built once on the Tier A pattern
  (`indptr`, `indices`). Each step overwrites its `.data` in place with `w · K_edge · α_donor`,
  with no reallocation. The net inflow is `C @ η − rowsum(C) · η`. Entries outside
  `active_edge_mask` get K = 0, so Tier C masks the CSR and does not rebuild it.
- **Gating:** for each directed entry (i, j), the donor is the endpoint with the higher η.
  - K_ij = K if h_donor > 0, and 0 otherwise.
  - Ties carry no flux, so the K value there doesn't matter.
  - Dirichlet cells are never donors in practice. Coastal active cells have z ≥ sea level (§4),
    so water only flows out to the ocean.
- **Limiter (§2):**
  - Each active cell's outflow rate is O_i = Σ_j C_ij · max(η_i − η_j, 0).
  - The scale factor is α_i = min(1, h_i·A_i / (dt·O_i)).
  - Every entry uses its donor's α. Entries (i, j) and (j, i) therefore get the same coefficient,
    so the flux stays antisymmetric and mass is conserved to roundoff.
  - This guarantees h_new ≥ h − α·O·dt/A ≥ 0, up to roundoff. Small negative values from roundoff
    are left in place, because clamping would break exact conservation.
- **dt (§3):** `min(cfl · min_i A_i / Σ_j w_ij K_ij, time to the next frame)`, recomputed every
  step from the gated K. If nothing conducts (Σ = 0 everywhere), dt is set by the frame interval
  alone.
  - The advective bound needs a Manning velocity, so it moves to Step 5.
  - The t_ramp bound applies only to non-constant g(t), which is out of scope here.
- **Initial condition (§4):** the island starts dry, with η = z on active cells. Dirichlet cells
  are pinned at η = sea_level and never updated.

## Files

**`hydrosim/config.py`**: add a frozen `HydroConfig` for the Tier D parameters, with validation
in `__post_init__`:
- `K: float = 5000.0` (m²/s): the constant conductance. Step 5 replaces it with Manning
  parameters and K_max.
- `rain_mm_hr: float = 10.0`: R0, the domain-mean rate, with the unit conversion done at the
  boundary (§5).
- `cfl: float = 0.5`: the safety factor c, which must satisfy 0 < c ≤ 1.

**`hydrosim/hydro/rain.py`**:
- `mm_per_hr_to_m_per_s(x)`.
- A `Rain` base class with `prepare(x, y, z, A)` and `rate(t) -> (n_active,)` in m/s, per §5.
- `UniformRain(R0_mm_hr)`. Here p = 1, which already satisfies the normalisation Σ A p / Σ A = 1,
  and g(t) = 1. Pulse and piecewise g(t) are deferred.

**`hydrosim/hydro/conductance.py`**:
- `edge_conductance(eta, h, rows, indices, edge_mask, K) -> (nnz,)`: the constant K with
  upwind dry gating described above.
- Step 5 rewrites this function's body for Manning.

**`hydrosim/hydro/stepper.py`**:
- A frozen `Problem` that holds the solver's inputs, assembled once. Its fields are `z`, `A`
  (NaN-free on active cells), the CSR pattern plus `rows` (`np.repeat` of the row indices), `w`,
  `active_idx`, `dirichlet`, `active_edge_mask` and `sea_level`.
  - Built by `Problem.from_tiers(mesh, terrain, partition)`.
  - It can also be constructed directly from arrays, so the tier-2 tests can use hand-built
    3-vertex systems.
- `initial_eta(problem) -> (N,)`: η = z on active cells and sea_level on Dirichlet cells.
- `stable_dt(problem, K_edge, cfl) -> float`.
- `step(problem, eta, K_edge, rain_rate, dt) -> (eta_new, StepFluxes)`.
  - `StepFluxes` holds `Q_in` (Σ A·rain) and `Q_out` (the flux on entries whose row is Dirichlet
    and whose column is active, summed independently rather than inferred from storage). It also
    holds `n_limited`, the number of cells with α < 1.
  - Pure: it returns a new array and never mutates `eta`. It overwrites the `.data` of the CSR
    held by `Problem`.
- `run(problem, config, rain, t_end, frame_interval) -> RunResult`.
  - Takes forward-Euler substeps that land exactly on each frame time.
  - `RunResult` stores, per frame: `t`, `h` on active cells (float32, as in §7), `storage`
    (Σ A·h), the cumulative ∫Q_in and ∫Q_out (accumulated as Σ dt·Q in float64), `n_steps`,
    `min_dt` and `max_dt`.
  - All of this is held in memory. The memmap recording and the viewer are Step 6.

**`scripts/hydro_run.py`** (a QA script with the PyVista exception, following the
`partition_render.py` argparse pattern; mesh, terrain and partition flags are generated from the
dataclasses):
- Flags: `HydroConfig` fields plus `--t-end-hr` and `--frame-min`.
- Runs the simulation, then prints the wall time, step count, dt range, per-step cost and the
  final relative mass-balance error.
- `--snapshots DIR` writes top-view PNGs of depth h at about 4 frame times. Dry cells are
  rendered transparent over a grey terrain.
- `--timeseries PATH` writes a matplotlib panel of Q_in and Q_out, storage, the relative mass
  error and dt over time.

**`tests/conftest.py`** (new): move the duplicated temp-CWD mesh fixtures out of
`test_terrain.py` and `test_partition.py` into **session-scoped** `mesh` (r = 50 m) and
`fine_mesh` (r = 15 m) fixtures.
- The 7 s fine mesh is then built once for the whole suite and shared by the partition and
  stepper tests.
- Behaviour is unchanged. Each fixture still builds inside its own temp directory.

## Tests: `tests/test_stepper.py`

**Tier 1, acceptance:**
1. **Mass conservation.** `cone_pit` on the r = 50 m mesh, starting dry with 50 mm/hr of rain,
   run long enough for outflow to reach the coast.
   - At every frame, `|ΔS − (∫Q_in − ∫Q_out)| ≤ 1e-12 · ∫Q_in`.
   - The test also asserts ∫Q_out > 0 (the Dirichlet edges really are exercised) and
     `n_limited > 0` at some step (the limiter really engaged).
2. **Well-balanced: lake at rest.** On the fine mesh with rain 0, set η = 0 on the `cone_pit`
   endorheic cells (z < 0, active) and η = z, dry, everywhere else.
   - Every neighbour outside the lake has z ≥ 0 = η_lake, so all fluxes are exactly zero.
   - After 100 steps η is **bit-identical**, and every per-step net flux is exactly 0.0.
3. **Well-balanced: flat surface over a varying bed, fully wet.** η = c > max z on every active
   cell, with rain 0. The net inflow is exactly 0.0 on every active cell that has no Dirichlet
   neighbour. Cells next to the ocean legitimately drain, since c ≠ sea level.

**Tier 2, closed form.** These use hand-built `Problem`s with w = 2, K = 10 and A = [100, 50],
on two active cells plus one Dirichlet cell. The expected values are worked out on paper.
- **Direction and magnitude:** η = [5, 3] with both cells wet gives dη/dt = [−0.4, +0.8].
  This catches a sign error, which would still pass the mass and well-balanced checks.
- **Dry gating:** if the donor is dry (h0 = 0), the flux is 0.
- **Limiter:** with h0 = 0.1 and dt = 1, O = 40 m³/s against 10 m³/s available, so α = 0.25.
  Cell 0 then ends at exactly h = 0, and η1 rises by 0.2.
- **`stable_dt`:** 0.5 · min(100/20, 50/40) = 0.625. Cell 1's row also contains the wet edge
  to the Dirichlet vertex. This was corrected in review; the plan originally said 1.25.
- **Rain conversion:** 3.6 mm/hr = 1e-6 m/s.

**Tier 3, contract:**
- **Positivity:** h ≥ −1e-9 m at every frame of the dry-start run.
- **Frame times:** they are exact multiples of `frame_interval`, and dt never exceeds it.
- **Determinism:** two identical runs give array-identical results.
- **Validation:** `HydroConfig` rejects K ≤ 0, rain < 0, and a CFL outside (0, 1].

## Out of scope

- **Step 5:** Manning K, the floor modes, the K_max cap and the advective dt bound.
- **Rain:** pulse and piecewise g(t), and the t_ramp bound.
- **Step 6:** memmap recording and the viewer.
- **Step 7:** steady-state criteria, the discharge-change diagnostic and benchmark decisions.
- No `pipeline.py`.

## Execution order (after approval)

1. Copy this plan to `.claude/notes/step-4-plan.md` and add a pointer to it in the roadmap.
2. Branch `step-4-diffusive-wave` off `main`.
3. Implement in this order, committing at each step: the conftest refactor (the suite must stay
   green) → `HydroConfig` → `rain.py` → `conductance.py` → `stepper.py` with its tier-2 tests →
   the tier-1 and tier-3 tests → `hydro_run.py`.
4. Close out with the `close-out-build-step` skill.

## Verification

- `uv run pytest` passes.
- `uv run python scripts/hydro_run.py --generator cone_pit --t-end-hr 24 --snapshots ... --timeseries ...`
  at R = 25 km. Check that:
  - the pit lake grows with a flat surface
  - runoff reaches the coast
  - Q_out rises toward Q_in minus the pit's capture
  - the mass error stays at roundoff level
- Manual QA sweep:
  - K ∈ {50, 500, 5000}. dt should scale as 1/K, and lake levels should be insensitive to K.
  - Rain ∈ {1, 10, 50} mm/hr.
  - R ∈ {5, 25} km.
  - 2 mesh seeds.
  - Record the per-step cost at N ≈ 14k and 55k. This is an early data point for the Step 7
    numpy-vs-numba decision.
