# Build Step 5: Depth-dependent (Manning) K — module-level plan

## Context

`HYDROSIM_PLAN.md` §6 step 5 covers Manning K, upwinding, the floor modes, the K_max cap and
the flux limiter. It has no acceptance check of its own ("—").

Step 4 already delivered two of those items:
- upwind dry gating, with K = 0 when the higher-η donor is dry
- the positivity limiter (donor α)

This step replaces the constant K with DECISIONS §2's Manning conductance:
- the switchable depth floor
- the hard K_max cap
- DECISIONS §3's advective dt bound
- symmetric tie-breaking (a Step 4 review note)

The stepper's seam is unchanged: `step()` still takes one K per CSR entry. Step 4's invariants
(mass to roundoff, well-balanced) must keep holding under the new K.

Your decisions:
- The floor defaults to `ramp` with h_min = 1 mm.
- Manning is the only conductance; `HydroConfig.K` is dropped.

> **Revised after code review (2026-10-23).** The first two items are your decisions.
> 1. **cfl now applies to the advective bound too.**
>    - The bound is dt_adv = cfl · min d/v. DECISIONS §3 applies c to the diffusive term only, so
>      this deviates from §3 as written.
>    - At the bare per-edge d/v, a cell draining through several downhill edges could export up
>      to 1.15× its contents. The limiter, meant as §2's rare backstop, clipped about 20
>      hillslope cells per frame.
>    - The tier-1 mass test now runs at cfl = 1 so that it still covers limited steps.
> 2. **The early-time frame-interval dt is accepted and documented.** While films are thin both
>    bounds exceed a frame, so dt is the frame interval, which §3 lists as a bound. To revisit
>    when Step 6 sets recording cadences.
> 3. **A degenerate coastline tie is accepted and documented in `edge_conductance`.** It needs a
>    dry vertex at z exactly equal to sea_level; that vertex takes the ocean's depth, giving
>    K = K_max.

## Numerics (DECISIONS §2/§3, as written)

For each directed CSR entry e = (i, j):

**Donor.** The donor is the endpoint with the higher η. On an exact tie, h_up = max(h_i, h_j).
- That rule is symmetric, so K_ij == K_ji holds **bit-exactly** on every entry, ties included.
  It replaces Step 4's row-endpoint tie rule.
- At ties S = 0, so K → K_max. The flux is still exactly zero, but `stable_dt` now sees
  symmetric, physical stiffness.

**Slope.** S = |η_i − η_j| / d_ij, where d_ij is the Delaunay edge length.
- d is computed once in `Problem` from `points`. Squared differences are symmetric, so d_ij == d_ji.
- S is floored at `_S_EPS = 1e-12`, a module constant rather than config. It exists only to
  avoid division by zero, and the cap makes its value irrelevant.

**Floor.** `apply_floor(h_up, h_min, mode)` takes:
- `none`: h
- `hard`: h where h > h_min, else 0
- `ramp`: h · smoothstep(h/h_min), with smoothstep(x) = x²(3 − 2x) on [0, 1] and 1 above

**Conductance.**
- K = min(h_f^(5/3) / (n √S), K_max), where h_f is the floored h_up.
- K is set to 0 off `edge_mask`, and wherever h_f = 0. This subsumes Step 4's `h_donor > 0`
  gating, because h_up = 0 gives K = 0 under all three floor modes.

**Velocity.** v = h_f^(2/3) √S / n per entry, the uncapped Manning velocity, as §3 writes it. It
is 0 wherever K = 0.
- With the cap active the true velocity K·S/h_f is smaller, so this choice is the conservative
  one.

**dt.** `min(cfl · min A/ΣwK, min_e d_e/v_e, rain.dt_cap(t), time to next frame)`.
- Per §3 the cfl factor applies to the diffusive term only.
- The advective term is inf when nothing flows.

Unchanged from Step 4:
- the limiter
- the bincount net inflow
- `h` as the prognostic variable
- Q_out bookkeeping
- the rain ramp

Cap mode is hard `min` only. §2 lists the harmonic blend as an option "if the kink matters", and
PLAN §7 says not to over-engineer, so it is deferred unless QA shows a kink artifact.

## Files

**`hydrosim/config.py` — `HydroConfig`.** Remove `K`. Add these fields, each validated:
- `manning_n = 0.035`, which must be > 0
- `K_max = 5000.0`, which must be finite and > 0
- `floor_mode = "ramp"`, which must be in {none, hard, ramp}
- `h_min = 1e-3` m, which must be > 0 when mode ≠ none

**`hydrosim/hydro/conductance.py`.** The body is rewritten.
- `apply_floor(h, h_min, mode)`.
- `EdgeFlow(K, v)`: a frozen dataclass of two (nnz,) arrays.
- `edge_conductance(eta, h, rows, indices, d, edge_mask, config) -> EdgeFlow`.

**`hydrosim/hydro/stepper.py`.**
- **`Problem` gains `d`:** a (nnz,) array of edge lengths, computed in both `from_arrays` and
  `from_tiers` by a shared helper. A zero d on an active edge raises ValueError, as the tier-2
  chain would otherwise divide by zero.
- **New `advective_dt(problem, v)`:** returns min d/v over v > 0, else inf.
- **`run()`:**
  - uses the new conductance
  - takes the 4-way dt min
  - records a per-frame `adv_bound_min` next to `dt_bound_min`, so QA can see which bound binds
- **Docstrings:** the module docstring and the run docstring are updated.

**`scripts/hydro_run.py`.**
- **Flags:** they come through the existing dataclass-generated parser, so `--floor-mode` and
  `--K-max` appear automatically. `type(field.default)` is `str` for `floor_mode`.
- **Stats:** the printout adds the advective bound.
- **Timeseries:** the dt panel gains an advective-bound line.

**`CLAUDE.md`.** The hydro_run comment changes from "constant K" to "Manning K", if it says so.

## Tests (`tests/test_stepper.py` updated, plus a new `tests/test_conductance.py`)

**Tier 1.** Step 4's acceptance tests are re-run under Manning K:
- `dry_start_run` switches to Manning with a low `K_max` (≈50) so the test stays fast.
- It still asserts mass ≤ 1e-12 relative, cum_out > 0 and that the limiter engaged.
- The bit-exact lake at rest still holds: S = 0 gives K = K_max, but Δη = 0.
- The flat-surface ulp bound is unchanged, since the bound is written in terms of the stable dt
  and K-agnostic.
- `_k_edge` becomes a Manning helper.

**Tier 2, closed form** (`test_conductance.py`). The points are given real coordinates, a chain
at x = 0, 10, 20 m. The expected values are computed by hand:
- **Uncapped Manning:** h_up = 1 m, S = 0.01 and n = 0.035 give K = 1/(0.035·0.1) = 285.714…
  m²/s and v = 0.1/0.035 = 2.857 m/s. Both directions must give identical values.
- **Upwinding:** K uses the donor's h, not the receiver's. Swapping which end is wet changes K
  from the expected value to 0.
- **Cap:** a deep, gentle edge gives K = K_max exactly.
- **Floors:** with h_min = 1e-3:
  - ramp at h = 5e-4 gives 2.5e-4 (smoothstep(0.5) = 0.5)
  - hard at h = 5e-4 gives 0
  - none passes h through
  - hard at h = 2e-3 is unchanged
- **Tie:** equal η with one end wet gives K_ij == K_ji == K_max.
- **`advective_dt`:** d = 10 and v = 2.857 give 3.5 s.

Step 4's step-level tier-2 tests (direction, limiter, `stable_dt`) keep passing hand-built
constant-K arrays to `step()`. They stay valid as-is. Only the dry-donor test moves to the
conductance file.

**Tier 3, contract:**
- **K symmetry:** K[e] == K[transpose(e)] bit-exactly on the r = 50 m mesh mid-run, from a
  mixed wet/dry state with lakes.
- **Positivity and determinism:** still checked, under Manning.
- **`HydroConfig` validation:** bad n, a K_max ≤ 0 or inf, an unknown floor mode, and h_min ≤ 0
  are each rejected.
- **`Problem`:** a zero edge length on an active edge is rejected.

## Manual QA (close-out)

The sweep matches DECISIONS §9, on `cone_pit` at R = 25 km and r = 300 m:
- **K_max sweep:** 750, 5000 and 50,000. Lake level, lake tilt (expected ≈ qL/K_max), the
  outflow hydrograph and dt should all converge, and I'll record wall time for each.
- **Floor modes:** none, hard and ramp. I'll look at early-frame renders for the expected
  "shell" artifact under hard, and compare runoff onset times.
- **Rain:** 1, 10 and 50 mm/hr. Sheet-flow depth should scale as rain^0.6.
- **Seeds:** 2 more, to check for bias.
- **Timing:** per-step cost against Step 4's 2.1 ms. This is the Step 7 input.
- **Bounds:** which dt bound binds, and where, the advective or the diffusive one.

## Out of scope

- harmonic cap blend
- spatially varying n
- numba and the hot-loop cleanup (Step 7)
- recording and the viewer (Step 6)
- steady-state criteria

## Execution order (after approval)

1. Copy this plan to `.claude/notes/step-5-plan.md`, and add a pointer to it in
   `implementation-plan.md`.
2. Create the branch `step-5-manning-k` off `main`.
3. Implement in this order, committing as I go:
   1. config
   2. conductance, with its tier-2 tests
   3. the stepper (`d`, the advective bound, `run()`)
   4. the updated tier-1 and tier-3 tests
   5. `hydro_run.py`
4. Close out with the `close-out-build-step` skill.

## Verification

- `uv run pytest` passes.
- `uv run python scripts/hydro_run.py --generator cone_pit --snapshots … --timeseries …` gives:
  - mass error at roundoff
  - min h = 0
  - a flat pit lake
  - Q_out approaching 0.94·Q_in, matching the K-independent capture found in Step 4
- The sweeps above are tabulated in `.claude/notes/step-5-qa.md`.
