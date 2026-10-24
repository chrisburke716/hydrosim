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
| 13,996 | 8,611 | 34 KB | 0.78 MB | 0.7 ms | 2.4 ms |
| 55,145 | 34,373 | 137 KB | 3.07 MB | 2.5 ms | 10.2 ms |

§7 predicted ~120 KB/frame at N ≈ 3×10⁴ active, and 137 KB at 34k active agrees. The head is
mostly `q_prev` (nnz float64), which is the `dq_rel` baseline. It doesn't grow with the run. The
per-frame overhead (append plus the discharge recompute) is about 3 ms at 14k against ~75–300 ms
of substeps per frame. At 55k it is about 13 ms against seconds. Both are negligible.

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

Over the 12 h default run:
- **`dq_rel`:** it falls from 1 to about 2e-2 by 4 h, blips at the pit-overflow transition
  (4–5 h, when the diffusive bound takes over at 12.5 s), and then settles at **1.6e-4 per frame
  from 8 h**.
- **`max |dh/dt|`:** it plateaus at **4.6e-4 m/s** from 5 h. That is the endorheic pit still
  filling, while storage keeps rising linearly.
- This is exactly DECISIONS §8's expectation: the discharge-field change isolates "rivers
  settled" from "lakes still leveling", and max |dh/dt| is dominated by the lake.

![timeseries 12 h](images/step-6-timeseries-12h.png)

## Code review

_Placeholder, to be filled after the independent review._
