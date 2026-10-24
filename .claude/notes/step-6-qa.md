# Step 6 QA — recording + scrub viewer

_Branch `step-6-recording-viewer`, 2026-10-23. Plan: [`step-6-plan.md`](step-6-plan.md)._

The step has no acceptance check of its own (PLAN §6). QA covers the following:
1. the refactor reproduces the step-5 numerics
2. recording and resume are exact
3. disk and append cost
4. the viewer visuals
5. a first look at the steady-state scalars

All runs below use `cone_pit` with R = 25 km, r = 300 m (N = 13,996, with 8,611 active) and the
default `HydroConfig`, unless noted.

## Refactor guard

`run()` is now a wrapper over `Simulation.advance()`. I compared it with a reference run pickled
from the pre-refactor code, on the r = 50 test mesh at 50 mm/hr over 1 h. Every `RunResult` field
was **bit-identical**: `t`, `h`, storage, cum_in/out, n_steps, both dt bounds, max_dt and
max_limited. The 12 h default run reproduces step 5's 2,260 substeps exactly.

## Recording and resume

| check | result |
|---|---|
| 3 h recorded, then extended to 6 h vs a fresh 6 h | `frames.f32`, `scalars.f64` and `head.npz` byte-identical (`cmp`) |
| `hydro_run --no-record` 6 h vs recorded | same stats line (substeps 532, out/in 0.5341, mass err 1.67e-15) |
| `kill -9` at ~6 s into a 12 h run (head at frame 49), then resumed to 12 h vs a fresh 12 h | all three files byte-identical |
| torn tail (partial h row plus a stray scalars row) | truncated on reopen, and the continued run is identical (`test_torn_tail_is_dropped_on_reopen`) |

The manual kill happened to land between frames, with frame and scalars rows equal to head.k + 1.
The torn-mid-append path is covered only by the unit test.

## Disk and append cost

| N | active | bytes per frame (h, float32) | `head.npz` (overwritten) | `append()` median | `discharge()` per frame |
|---|---|---|---|---|---|
| 13,996 | 8,611 | 34 KB | 4.1 MB | ~2 ms | 2.4 ms |
| 55,145 | 34,373 | 137 KB | 16.2 MB | 7.8 ms | 10.2 ms |

_Post-review numbers: the head now carries 6 frames of discharge history for the ~1 h windowed
`dq_rel`. Before that it was 0.78 / 3.07 MB with appends of 0.7 / 2.5 ms._

§7 predicted ~120 KB/frame at N ≈ 3×10⁴ active, and 137 KB at 34k active agrees.
- **Head size:** the head is mostly `q_hist`, which is 6 × nnz float64. It doesn't grow with the
  run.
- **Per-frame overhead:** append plus the discharge recompute costs about 4 ms at 14k, against
  ~75–300 ms of substeps per frame. At 55k it is about 18 ms against seconds. Both are
  negligible.
- **Disk churn:** rewriting the 16 MB head at 55k is about 2.3 GB of disk writes per simulated
  day at 10-minute frames. That's acceptable, but if it ever matters, write the head every few
  frames instead.

## Viewer

- Off-screen screenshots (`view_run.py --screenshot`) at 1 h and 12 h:
  - The terrain is coloured by elevation.
  - The water mesh's opacity ramp runs from 1 mm (transparent) to 1 m (opaque).
  - The ocean is opaque at sea level.
  - The hydrograph sits in the lower right with a frame marker.
  - A readout shows t, storage, mass error, max dh/dt and dq_rel.
  - The default 10× exaggeration shows no visible z-fighting, with an offset of 0.01 r.
- The live path was driven off-screen through `Viewer.tick()`:
  - **Ticks:** each one advances one frame and appends it, and the slider range and view follow
    the head.
  - **Scrubbing:** dragging back to frame 3 unpins, and further ticks grow the head without
    moving the view.
  - **Re-follow and pause:** re-follow jumps to the head, and "run" off pauses the sim.
  - **Timing:** ticks took 15–60 ms each over the first hour of simulated time.
  - **Post-review re-check:**
    - scrubbing off the head unchecks the follow box
    - a slider drag on a 1-frame run no longer unpins
    - a second `open_run` on the same run is refused
    - a replay viewer picks up frames appended by the writer on its next tick
- One finding: under uniform rain the whole island carries a ~26 mm sheet. That gives α ≈ 0.47,
  so the island reads as blue-tinted. That is physically right, but it will hide channels on real
  terrain. Raising `H_LO` (e.g. to 1 cm) is a one-line knob, to revisit at step 8.
- **Not verified by me:** interactive mouse dragging and checkbox clicks in a real window, and
  whether the render stutters at the stiff-lake stage (~300 ms/frame at 14k, seconds at 55k).
  It needs a quick hands-on run:
  `uv run python scripts/view_run.py --generator cone_pit`.

![viewer at 1 h](images/step-6-viewer-1h.png)
![viewer at 12 h](images/step-6-viewer-12h.png)

## Steady-state scalars (input to Step 7)

The run is 12 h at the default settings. After review, `dq_rel_window` was added, computed over
round(3600 / frame_interval) = 6 frames.

| t (h) | dq_rel (per frame) | dq_rel_window (~1 h) | max \|dh/dt\| (m/s) |
|---|---|---|---|
| 2 | 9.8e-2 | 6.4e-1 | 1.05e-3 |
| 4 | 3.2e-2 | 2.1e-1 | 1.20e-3 |
| 6 | 3.8e-3 | 4.2e-2 | 4.46e-4 |
| 8 | 1.5e-4 | 1.5e-3 | 4.46e-4 |
| 12 | 1.5e-4 | 9.2e-4 | 4.46e-4 |

From this:
- **`dq_rel`:** it falls from 1 to about 2e-2 by 4 h, blips at the pit-overflow transition
  (4–5 h, when the diffusive bound takes over at 12.5 s), and then settles at **1.6e-4 per frame
  from 8 h**.
- **`max |dh/dt|`:** it plateaus at **4.6e-4 m/s** from 5 h. That is the endorheic pit still
  filling, while storage keeps rising linearly.
- This is exactly DECISIONS §8's expectation: the discharge-field change isolates "rivers
  settled" from "lakes still leveling", and max |dh/dt| is dominated by the lake.
- **The floor is a drift, not noise:** the windowed value levels off at ~9e-4, about 6× the
  per-frame floor. The residual change is therefore a steady trend, most likely the pit lake
  still filling and slowly shifting the discharge into it, not frame-to-frame noise. For
  Step 7's criterion comparison: a dq threshold on this terrain needs to sit above that floor,
  or be computed on edges outside the endorheic basin.

![timeseries 12 h](images/step-6-timeseries-12h.png)

## Code review

An independent review agent ran `/code-review` plus its own pass over `main...step-6-recording-viewer`.
I reproduced the load-bearing claims before acting on them:
- the two-writer corruption, via the reviewer's `two_writers.py`, where the t column read
  `[0, 600, 600, 1200, 1200]`
- the follow-checkbox desync
- the 600 vs 600.0 key split

**Fixed, mechanical (auto-applied):**
- `Recorder.append` now rejects a frame that isn't the next row on disk (with a test).
- `run_key` hashes `float(frame_interval)`.
- `water_arrays` clamps roundoff-negative h, which would otherwise make alpha NaN.
- `run()` keeps float32 frames plus scalars only. It previously held every frame's (N,)
  float64 h, about 5× the memory.
- Missing docstrings were added on the public helpers.

**Fixed, by your decision:**
- **Two writers on one run silently interleaved frames.** `open_run` now takes an exclusive
  `flock` on `<run_dir>/lock`, held until `close()`, so a second writer fails fast. Readers are
  unaffected. There is a test for it.
- **`dq_rel` wasn't windowed per DECISIONS §8.** I added `dq_rel_window` (a recorded column),
  shown in the plot and the viewer readout. The checkpoint carries the discharge history
  (`q_hist`), so resume stays bit-identical; the resume test now spans the window.
  `_STEPPER_CODE_VERSION` was bumped to 2.
- **Strict h ≥ 0 on resume.** Checkpoints now skip the sign check, because the limiter is only
  non-negative to roundoff. A user-supplied h0 is still checked. There is a test for it.
- **Viewer state bugs:**
  - the follow box is synced when scrubbing unpins
  - the single-frame slider is clamped
  - the 1 ms timer became a 20 ms live tick, and a no-op when paused
- **Replay auto-refresh:** `--replay` re-reads the recording every 2 s, so a run being written
  by `hydro_run.py` can be watched live and safely.

**Accepted / not done:**
- **`meta.git.dirty` counts untracked files.** The untracked `snapshots/` marks runs dirty.
  You chose not to change this.
- **Duplicated tier/flag setup in `view_run.py` and `hydro_run.py`.** The run key depends on
  both staying identical. A shared helper would start the `pipeline.py` that PLAN §4 defers, so
  it was left as is. The run-key test plus resume validation catch divergence only partly:
  diverging flags would just key a different run.
- **`test_frame_steady_state_scalars` is not a closed form.** It recomputes `dq_rel` and
  `max_dhdt` from frame states with the same formula; the plan promised a hand-built chain case.
  I kept it as a wiring check: it catches wrong-baseline and wrong-normaliser bugs.
  `discharge()` itself has a closed-form test.
