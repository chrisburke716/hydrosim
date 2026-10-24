# Build Step 7: Benchmark + numba, K_max sweep, steady-state criteria — module-level plan

## Context

PLAN §6 step 7: "Benchmark per-step cost (decides numpy vs `numba`); sweep K_max; compare
steady-state criteria." There is no invariant acceptance check. DECISIONS §9 lists the
empirical tasks, §8 lists the steady-state candidates (still provisional), and PLAN §5 says to
start in numpy and move the inner step to numba only if a step costs more than a few ms.

**Measured during planning** (main @ e705625, M2, `cone_pit` R = 25 km, wet state, one substep):

| N | nnz | edge_conductance | step | stable_dt | advective_dt | total |
|---|---|---|---|---|---|---|
| 13,996 | 82,924 | 1.75 ms | 1.24 ms | 0.40 ms | 0.13 ms | **3.5 ms** |
| 55,145 | 328,770 | 8.64 ms | 5.73 ms | 1.71 ms | 0.75 ms | **16.9 ms** |

Both sizes are over the threshold, so numba goes in. `numba 0.68` / `llvmlite 0.50` resolve
against the current numpy 2.5.4.

Your decisions:
- a **fused undirected-edge numba kernel**, with the numpy functions kept as the reference
  oracle
- **choose a criterion and add `--until-steady`**
- for K_max: **re-time, run longer (to the pit spill), and add 55k**

## 1. numba kernel (`hydrosim/hydro/kernel.py`, new)

> **Implementation note (2026-10-24): bit-identical, so no version bump.** The plan below
> expected roundoff-level differences and a bump to `_STEPPER_CODE_VERSION` 3. Instead, the
> kernels compute K/v once per undirected edge but accumulate every per-row sum sequentially in
> CSR entry order, exactly as numpy's `bincount` does. Q_in and Q_out (numpy pairwise sums)
> stay in numpy. That makes the numba path **bit-identical** to the reference:
> - The oracle tests assert equality.
> - A fresh 12 h `cone_pit` recording matches the step-6 numpy recording byte for byte.
>
> So `_STEPPER_CODE_VERSION` stays 2 and existing runs remain valid to extend.

- **Edge list, built once per `Problem`** (new field `edges`, built in both constructors):
  - the undirected active edges e = (i, j) with i < j, taken from the CSR entries with
    `edge_mask` and `rows < indices`
  - `ei`, `ej`, `w_e` and `d_e` as contiguous arrays
  - The directed-entry arrays stay, because `discharge()` (numpy, once per frame) and the
    reference path use them.
- **`bounds_kernel(h, z, dirichlet, sea_level, A, ei, ej, w_e, d_e, n, K_max, floor_code, h_min, cfl) -> (K_e, d_eta_e, stable, adv)`:**
  - It makes one pass over the edges: η is computed inline (with Dirichlet pinned to
    sea_level), then the upwind h, the floor, S, cbrt, K and v, exactly the operation
    sequence of `edge_conductance`.
  - K is computed **once per edge**, so K_ij = K_ji and the flux antisymmetry hold by
    construction.
  - It accumulates row_sum[i] and row_sum[j] += w K, and tracks min d/v.
  - A second short loop forms `cfl · min A_i/row_sum_i` over active vertices.
  - The floor mode is an int code. There is no fastmath, since it would break the IEEE
    tie/sqrt reasoning in `conductance.py`.
- **`flux_kernel(h, A, active, dirichlet, ei, ej, w_e, K_e, d_eta_e, rain_rate_full, dt) -> (h_new, Q_in, Q_out, n_limited)`:**
  1. the donor outflow O_i, as in DECISIONS §2
  2. α_i = min(1, h_i A_i/(dt O_i))
  3. flux_e = w K Δη · α_donor, scattered as +flux to j and −flux to i
  4. the update h_new = h + dt(net/A + rain) on active vertices
  5. Q_out summed over the Dirichlet vertices
- **`Simulation.advance()`** calls the two kernels and chooses dt in Python between them, since
  `rain.dt_cap(t)` and `rain.rate(t)` stay Python. The substep rule is unchanged.
  - A private `backend="numba" | "numpy"` constructor argument selects the path. It is not a
    config field and not in the run key: recordings always use numba, and the numpy backend
    exists for the benchmark and for trajectory comparisons in tests.
- **Expected agreement with numpy:**
  - K, v and the bounds should be bit-equal or nearly so, since they use the same operations
    per edge.
  - h_new differs at roundoff, because the reduction order differs (scatter vs `bincount` over
    directed entries).
  - So `_STEPPER_CODE_VERSION` → 3, and old runs are orphaned rather than extended.
  - Mass is still conserved to roundoff, and a flat lake still gives exactly zero flux
    (Δη == 0 per edge).
- **Packaging:**
  - `numba` becomes a required dependency in `pyproject.toml` via `uv add numba`.
  - `@njit(cache=True)`, so the ~1–2 s compile is paid once per code change.
  - Single-threaded. `parallel=True` would race on the scatter, so it's out of scope unless
    the benchmark at large N demands it.

## 2. Benchmark (`scripts/benchmark_step.py`, new)

- **Meshes:** R = 25 km at r = 600, 300, 212 and 150 m (N ≈ 3.5k, 14k, 28k, 55k), plus
  optionally `--r 106` (≈110k; the cold mesh build is slow).
- **Spin-up:** `cone_pit`, advanced to a wet state with a lake (default 6 h; numba makes this
  cheap).
- **Timing:**
  - It times each numpy component, the numpy substep total, and the two numba kernels with the
    whole numba substep, as the median of ≥ 50 reps after warm-up.
  - It also times a full `advance()` frame both ways.
- **Output:** a table of ms/step, ns per edge and speedup against N. Its results go in the QA doc.
  The numba decision is made at the planning stage. The benchmark confirms the gain and records
  where the cost goes.

## 3. Steady-state criteria (`hydrosim/hydro/steady.py`, new)

- **Pure functions over the recorded scalar series** (a `RunResult` or `Recording.scalars`), so
  there is no new stored column and no extra code-version bump. The window is
  w = round(DQ_WINDOW_S / frame_interval) frames, as for `dq_rel_window`.
  - `mass_imbalance_window`: |ΔI − ΔO| / ΔI over the window, with ΔI and ΔO from
    cum_in/cum_out (DECISIONS §8 candidate 2)
  - `max_dhdt_window`: the max of `max_dhdt` over the window (candidate 1, windowed)
  - `dq_rel_window`: already recorded (candidate 3)
- **`is_steady(scalars, frame_interval, criterion, tol) -> bool` at the last frame.** The
  criterion name and its default tol are module constants, set after the comparison with your
  sign-off.
- **Comparison runs:** all at N = 14k, recorded, with `hydro_run --t-end-hr` extending.
  - `cone` (exorheic, so a true steady state) at 1, 10 and 50 mm/hr
  - `cone_pit` at 10 mm/hr, until the pit spills, capped at about 10 simulated days
- **What to report:**
  - for each criterion, the time it first drops below 1e-2, 1e-3 and 1e-4
  - the "truth" time, when the windowed Q_out is within 0.1% of its final value
  - how each criterion behaves on the closed basin before and after the spill
- **Choice:** I'll propose a criterion and tol in the QA doc, and you decide. DECISIONS §8 then
  gets the choice recorded, as a doc edit you sign off.
- **`hydro_run.py --until-steady [--steady-tol X]`:** it extends frame by frame (recorded, or
  in memory with `--no-record`) until `is_steady`, or until `--t-end-hr`, which then acts as a
  cap, and prints which happened. The timeseries steady panel gains the mass-imbalance curve.

## 4. K_max sweep (`scripts/kmax_sweep.py`, new)

- **N = 14k, `cone_pit`, to the pit spill (capped):** K_max = 750, 1,500, 5,000, 15,000 and
  50,000. **55k:** 750 and 5,000 for about 2 days.
- Each run goes through `open_run` under `--runs-root` (default `runs/`, so the runs are
  reusable). The wall time of the frames advanced in this invocation is printed, and cached
  frames are reported as cached rather than timed.
- **Overlays and table:**
  - the Q_out hydrograph
  - lake η against t (the step-5 definition: pit-region cells within 0.2R with h > 0.5 m) and
    the lake tilt
  - storage
  - dt_bound_min
  - substeps per day and wall time per day
- **Expected:** convergence as in step 5, and cost ∝ K_max on the lake. I'll confirm 5,000 or
  propose a change, which would be a DECISIONS §2 edit needing your sign-off. The QA doc notes
  that the 3–4-cell cone_pit lake is a weak test, and that the sweep is repeated on real
  terrain at step 8.

## Tests

- **Kernel vs numpy reference** (`tests/test_kernel.py`, tier 2), on the shared conftest meshes:
  - with random wet states plus a lake, for all three floor modes:
    - K per edge equals `edge_conductance` K at both directed entries
    - `stable` and `adv` match `stable_dt` and `advective_dt`
    - `h_new`, Q_in, Q_out and n_limited match `step` to ~1e-13 relative
  - a limiter-engaged state (n_limited > 0, matching), and an exact-tie edge
  - a whole short trajectory run through numba vs numpy to tolerance
- **Tier 1:** the existing step-4/5 acceptance tests (mass conservation, well-balanced flat
  lake, limiter, advective bound) now run through `Simulation` and therefore through numba,
  unchanged. The resume and recording tests stay bit-identical within the numba path.
- **`steady.py` closed forms** (tier 2): hand-built cum_in/cum_out/max_dhdt series with the
  windowed values computed on paper, and `is_steady` at both sides of the threshold.

## Docs / CLAUDE.md

- Commands: `benchmark_step.py`, `kmax_sweep.py` and `--until-steady`.
- Gotcha: the numba kernel and the numpy reference (`conductance.py` / `stepper.step`) must be
  changed together. The tests compare them, and either change bumps `_STEPPER_CODE_VERSION`.
- `.claude/notes/step-7-plan.md`, with a pointer in `implementation-plan.md`.

## Out of scope

- `parallel=True` and threading
- semi-implicit integration
- per-catchment balance (step 9)
- the K_max sweep on real terrain (step 8)
- jitting `discharge()`, which runs once per frame

## Execution order

1. Save the plan to the notes and branch `step-7-benchmark`.
2. `uv add numba`. Add the edge list to `Problem` and write the kernels, the kernel tests and
   the Simulation backend, then bump the version.
3. `benchmark_step.py`.
4. `steady.py` and its tests, plus `hydro_run --until-steady`.
5. `kmax_sweep.py`.
6. Close out with the `close-out-build-step` skill. The comparison and sweep runs are the QA, and
   the criterion and K_max choices go to you there.

## Verification

- `uv run pytest`: all existing tests plus the new ones pass.
- `uv run python scripts/benchmark_step.py`: the numba substep is several times faster at both
  14k and 55k, and the numpy columns reproduce the planning numbers above.
- `hydro_run.py --generator cone_pit --t-end-hr 12`: the same out/in (0.7382) and mass error to
  roundoff as step 6, with the substep count within a few of 2,260. It isn't required to be
  bit-identical.
- `hydro_run.py --generator cone --until-steady` stops, and reports the time and criterion.
