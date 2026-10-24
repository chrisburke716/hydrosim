# Build Step 6: Recording + scrub viewer — module-level plan

## Context

`HYDROSIM_PLAN.md` §6 step 6 is "Recording + scrub viewer", with no acceptance check ("—"). The
design is settled in DECISIONS §7:
- Recording is always on (with a flag to disable it) and stores float32 `h` per active vertex
  per frame, at a fixed simulated-time cadence.
- `z` and the active index are stored once per run.
- Each frame gets sidecar scalars.
- The config and git commit are saved with the run, and the run is keyed on a hash of the full
  parameter set.
- The PyVista viewer has a slider and "follow live", and is single-threaded: each render tick
  advances the sim by one frame.
- The water mesh covers the full domain and is opacity-masked by depth.

Today `stepper.run()` integrates in a single batch and returns in-memory frames (`RunResult`).
That fits neither an open-ended run nor a live viewer.

Your decisions:
- Keep one **float64 head checkpoint** so that extending a run is bit-identical to running it
  straight through.
- Use **raw append + `np.memmap`** for frame storage, rather than chunked `open_memmap`.
- `hydro_run.py` **records by default**, with `--no-record` to turn it off.

## 1. Stepper: frame-at-a-time `Simulation` (`hydrosim/hydro/stepper.py`)

- **New class `Simulation(problem, config, rain, frame_interval, start: Checkpoint | None)`:**
  - It holds the mutable Tier D runtime state: `h` (float64, full N), `k`, `t = k·frame_interval`,
    `total_in`, `total_out` and `steps`.
  - `advance() -> Frame` integrates one frame interval. The body is today's inner `while` loop,
    moved verbatim, so the numerics are unchanged.
- **New frozen `Frame`:** it holds `k`, `t`, `h` (float64 copy) and `storage`, plus `cum_in`,
  `cum_out` and `n_steps`. It also holds that interval's diagnostics: `dt_bound_min`,
  `adv_bound_min`, `max_dt`, `max_limited`.
  - It adds two frame-level steady-state scalars from DECISIONS §8:
    - `max_dhdt`: max over active vertices of |h_k − h_{k−1}| / frame_interval. This is
      frame-averaged, not per substep.
    - `dq_rel`: the relative change in the per-entry discharge vector q = w K Δη, ‖q_k − q_{k−1}‖₂ /
      ‖q_k‖₂, using one `edge_conductance` call per frame. It is NaN at k = 0 or when ‖q_k‖ = 0.
      Windowing (~1 h) is left to the viewer and plots, not stored.
- **New frozen `Checkpoint`:** it holds `k`, `h` (float64, N), `total_in`, `total_out`, `steps` and
  `q_prev`, which is `dq_rel`'s previous discharge.
  - It covers everything needed to continue bit-identically. t is k·frame_interval exactly,
    and rain only depends on t.
  - `Simulation.checkpoint()` returns one.
  - The h0 validation currently in `run()` moves into `Simulation.__init__`, and applies to the
    checkpoint's h.
- **`run(...)`** keeps its signature and `RunResult`. It is reimplemented as "build a
  `Simulation`, collect `advance()` frames". The existing step-4/5 tests (mass, well-balanced,
  limiter, advective bound, determinism) therefore guard the refactor unchanged.
- **New constant `_STEPPER_CODE_VERSION = 1`.** It is folded into the run key, following the
  project's "cache keys see config, not code" convention.

## 2. Recorder (`hydrosim/record.py`, new)

A run directory lives at `./runs/<run_key>/`. It is CWD-relative like the tier caches, and
`/runs/` is already gitignored. It contains:

| file | content | written |
|---|---|---|
| `meta.json` | run key and the inherited partition key, all config dataclasses (`asdict`) and the rain class name, `frame_interval`, `n_active`, scalar column names, git commit + dirty flag (`git rev-parse`/`status --porcelain`; `null` if git is unavailable), creation time | once |
| `static.npz` | `z` (N), `active_idx`, `dirichlet`, `sea_level` | once |
| `frames.f32` | raw float32 rows of `h[active_idx]`, appended | per frame |
| `scalars.f64` | raw float64 rows: t, storage, cum_in, cum_out, n_steps, dt_bound_min, adv_bound_min, max_dt, max_limited, max_dhdt, dq_rel | per frame |
| `head.npz` | float64 `Checkpoint`, written to a temp file then `os.replace` | per frame, last |

- **`run_key(partition, hydro, rain, frame_interval) -> str`:**
  `cache.tier_key(partition_key=…, stepper_code_version=…, rain=type(rain).__name__,
  frame_interval=…, **asdict(hydro))`. The rain parameters live in `HydroConfig`, so they are
  already covered. `t_end` is excluded because a run is open-ended and extends in place.
- **`Recorder.open(root, problem, partition, configs, rain, frame_interval) -> (Recorder, Checkpoint | None)`:**
  - On a new key it creates the directory, writes meta and static, and returns `None`, meaning a
    fresh start.
  - On an existing key it validates meta (the key and `n_active` match) and returns the head
    checkpoint.
  - Crash safety: on reopen it truncates `frames`/`scalars` to `head.k + 1` rows. The write order
    is frame, then scalars, then head, so a torn final frame is dropped and the run resumes from
    the last complete one.
- **`Recorder.append(frame, checkpoint)`:** appends to `frames.f32` and `scalars.f64`, flushes, and
  then replaces `head.npz`.
- **`Recording.load(run_dir)`:**
  - It returns a read-only view: `meta`, `static`, `h` as an `np.memmap` of shape
    `(n_frames, n_active)` (n_frames is taken from the file size and clipped to the complete rows),
    and `scalars` as a dict of column arrays.
  - `refresh()` re-maps after growth, so the live viewer sees new frames.
  - `to_run_result()` lets `hydro_run.py`'s plots consume a recording unchanged.
- **New `RecordConfig` in `config.py`:**
  - `enabled: bool = True` (the §7 disable flag), `frame_interval_s: float = 600.0` (§7's
    10-minute cadence), and `root: str = "runs"`.
  - Validation: frame_interval_s must be finite and > 0.

## 3. Viewer (`hydrosim/viz/viewer.py`, new; PyVista allowed here per PLAN §4)

- **Terrain:** a static PyVista surface from `to_pyvista(points, delaunay)` with points
  (x, y, z·exag), coloured by elevation.
- **Water:** a second surface with the same triangulation, created once (§7: permanent, so no
  topology changes). Each frame updates two arrays in place:
  - point z = (η + offset)·exag, where η = z + h, Dirichlet vertices sit at sea level, and offset
    is a small fraction of r to avoid z-fighting
  - a per-point opacity from depth: α = clip((log10 h − log10 h_lo) / (log10 h_hi − log10 h_lo),
    0, 1), with h_lo = 1 mm and h_hi = 1 m by default, so dry cells are fully transparent and the
    ocean is opaque
  - colour by log-depth
- **`water_arrays(z, h_active, active_idx, dirichlet, sea_level, …)`:** a pure function returning
  (eta, alpha, log_h), so the per-frame mapping is testable without a window.
- **Scrub slider:** frame index over `[0, n_frames−1]`, with `interaction_event="always"` so
  dragging scrubs. It reads frames from the recording memmap.
- **"Follow live" checkbox:** while it is on, a `add_timer_event` tick calls
  `sim.advance()` → `recorder.append()` → `recording.refresh()`, moves the slider range and value to
  the head, and redraws. When it is off, the tick does nothing. With no `Simulation` attached, as in
  pure replay, the checkbox is hidden.
- **Sidecar panel:** a `pv.Chart2D` in a lower viewport plots frame-averaged Q_in/Q_out (from
  Δcum/Δt) and storage against t, with a vertical marker at the current frame. A text overlay
  shows t, storage, mass-balance error, max_dhdt and dq_rel at the slider frame.
- **Threading:** none, per §7. "Thread only if the render loop stutters" is re-evaluated in QA, not
  pre-built.

## 4. Scripts

- **`scripts/view_run.py` (new):**
  - It builds the tiers like `hydro_run.py`, using the same dataclass-generated config flags, and
    opens or resumes the recording.
  - It launches the viewer in follow-live mode, with `--replay` to view without simulating and
    `--exag` for vertical exaggeration.
  - `--t-end-hr` (optional) stops live advancing at that time.
- **`scripts/hydro_run.py`:**
  - By default it records through `Simulation` and `Recorder`, advancing until `t_end`, so it
    extends an existing run if one is present. The plots come from `Recording.to_run_result()`.
  - `--no-record` keeps the old in-memory `run()` path.
  - It prints the run directory.
  - Its docstring is updated, since it no longer says it isn't the recorder.
- **`CLAUDE.md`:**
  - Add the `view_run.py` command line.
  - Note that `./runs/` is CWD-relative like the caches.
  - Note that the run key includes `_STEPPER_CODE_VERSION`, so any numerics change must bump it or
    stale runs get extended silently.

## Tests (no tier-1 acceptance check for this step; tiers 2-3 only)

New `tests/test_record.py`, plus additions to `test_stepper.py`. All of them use tmp-dir chdir and
the shared `conftest.py` meshes.
- **Refactor guard:** `run()` output is bit-identical to collecting frames from `Simulation` (the
  existing step-4/5 tests also continue to pass).
- **Resume is bit-identical:** a 2-frame run, closed, reopened and run 2 more frames, equals a
  4-frame uninterrupted run in `frames`, `scalars` and the head checkpoint.
- **Round trip:** appended frames read back equal to `h[active_idx]` as float32, and the scalars
  match the `Frame` fields. Growth across many appends is covered.
- **Torn write:** a partial row appended to `frames.f32` after the last head is truncated on
  reopen, and the run continues correctly.
- **Run key:** it changes with any `HydroConfig` field, with `frame_interval`, and with the
  partition key; it is unchanged by `t_end`.
- **Meta:** meta contains the configs and a commit field.
- **Closed form for `dq_rel` / `max_dhdt`:** on the 3-node chain with hand-set states, the
  expected values are computed on paper.
- **Closed form for `water_arrays`:** α at h = 1e-2 m with the default (1 mm, 1 m) is 1/3; dry
  gives α = 0; Dirichlet gives η = sea_level and α = 1. This is a pure-numpy test, with no window.
- **`RecordConfig` validation.**

Interactive viewer behaviour is glue code and is checked by manual QA, not by tests, per the
Testing philosophy.

## Manual QA (close-out)

- **Live run:** `view_run.py` on `cone_pit` at R = 25 km, r = 300 m. Watch the dry start, the sheet
  flow and the pit filling. Check scrubbing back during the run, re-pinning to the head, and that
  render ticks don't stutter. Measure tick time against sim time per frame.
- **Interrupted runs:** kill mid-run and reopen to check the resume, and confirm the torn-frame
  path manually.
- **Replay** of a hydro_run-recorded sweep run.
- **Visual check:** the shoreline opacity ramp, no z-fighting, and the ocean opaque. Take 2-3
  screenshots via `plotter.screenshot`.
- **Disk/frame size and append cost** at N = 14k and 55k. §7 predicts ~120 KB/frame at 3×10⁴.
- **Steady-state scalars:** check that `dq_rel` and `max_dhdt` behave sensibly over 12 h (they
  feed Step 7's criterion comparison).

## Out of scope

- frame decimation or coarsening for very long runs
- float16 compression
- threading
- the steady-state criterion choice (Step 7)
- per-catchment balance (Step 9)
- live parameter manipulation

## Execution order (after approval)

1. Save this plan to `.claude/notes/step-6-plan.md` and add a pointer in `implementation-plan.md`.
2. Branch `step-6-recording-viewer` off `main`.
3. Implement and commit in this order:
   1. `Simulation`, `Frame` and `Checkpoint`, with `run()` as a wrapper, and the refactor-guard
      test
   2. `RecordConfig`, `record.py` and its tests
   3. `viz/viewer.py` and the `water_arrays` test
   4. `view_run.py` and the `hydro_run.py` changes
   5. `CLAUDE.md`
4. Close out with the `close-out-build-step` skill.

## Verification

- `uv run pytest` passes, including the unchanged step-4/5 suite.
- `uv run python scripts/hydro_run.py --generator cone_pit --t-end-hr 3` records into `runs/<key>/`.
  Re-running it with `--t-end-hr 6` extends the run, and the stats match a fresh 6 h run exactly.
- `uv run python scripts/view_run.py --generator cone_pit` opens the live viewer. `--replay` scrubs
  the same run.
