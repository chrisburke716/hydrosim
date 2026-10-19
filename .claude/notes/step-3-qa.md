# Build Step 3 (Tier C partition) — QA record

Manual QA done before asking for merge review of `step-3-partition` into `main`. Automated test
results aren't repeated here; see `tests/test_partition.py` (and the `cone_pit` closed-form test
in `tests/test_terrain.py`) for the tier 1/2/3 checks, and `step-3-plan.md` for the design.

## Visual render

`scripts/partition_render.py` colours each vertex by partition category:
- **blue:** ocean, which is Dirichlet
- **tan:** active land
- **magenta:** endorheic, meaning active but below sea level

It also overlays the sea-level contour in black, the ring in red and the Dirichlet-coupling
edges in gold. A coupling edge has one active endpoint and one Dirichlet endpoint, so it is
where Step 4's outflow leaves the domain.

**`cone_pit`, production scale, defaults** (R = 25 km, r = 300 m, sea level 0):
- The pit is classified endorheic, not ocean.
- The coupling band is unbroken along the whole coast.
- There are no stray Dirichlet vertices or coupling edges inland.

![cone_pit at R = 25 km](images/step-3-partition-pit-R25km.png)

**Sea level 500 m:**
- The island shrinks to ρ ≈ 0.5.
- The pit grows to 175 vertices and sits about one pit-radius inside the new coast, still
  closed and still active.

![sea level 500 m](images/step-3-partition-sea500.png)

**Coarse case** (R = 5 km, 611 points):
- At this scale individual coupling edges are visible. They form a single zig-zag band that
  straddles the contour, which is the expected one-edge-thick Dirichlet/active interface.
- The pit resolves to **a single vertex**. The sub-sea-level radius of the pit is about 0.04R,
  so `cone_pit` only gives a meaningful basin when r ≪ 0.04R, about 200 m at R = 5 km.
- Step 4 lake-fill tests should use R = 25 km at the default r, or a finer r.

![R = 5 km coupling edges](images/step-3-partition-R5km-edges.png)

## Parameter sweep

How the columns were computed:
- **==BFS:** compares `build_partition`'s Dirichlet mask with an independent pure-Python BFS
  flood-fill from the ring, written for QA only. It does not use scipy csgraph.
- **z ≥ sea Dirichlet:** counts Dirichlet vertices that are not below sea level. It must be 0.
- **Coupling ρ:** the radial range of the vertices on coupling edges.
- **ms:** the `build_partition` wall time on a warm mesh and terrain cache.

| seed | R (km) | generator | sea level (m) | N | Dirichlet | active | endorheic | coupling edges | coupling ρ | ==BFS | z ≥ sea Dirichlet | ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 25 | cone | −100 | 13,996 | 3,905 | 10,091 | 0 | 738 | 0.839–0.878 | yes | 0 | 3.3 |
| 0 | 25 | cone | 0 | 13,996 | 5,385 | 8,611 | 0 | 680 | 0.773–0.814 | yes | 0 | 1.0 |
| 0 | 25 | cone | 200 | 13,996 | 7,195 | 6,801 | 0 | 612 | 0.686–0.725 | yes | 0 | 1.0 |
| 0 | 25 | cone | 500 | 13,996 | 10,555 | 3,441 | 0 | 429 | 0.480–0.521 | yes | 0 | 1.3 |
| 0 | 25 | cone_pit | −100 | 13,996 | 3,905 | 10,091 | 12 | 738 | 0.839–0.878 | yes | 0 | 1.1 |
| 0 | 25 | cone_pit | 0 | 13,996 | 5,385 | 8,611 | 26 | 680 | 0.773–0.814 | yes | 0 | 1.1 |
| 0 | 25 | cone_pit | 200 | 13,996 | 7,195 | 6,801 | 63 | 612 | 0.686–0.725 | yes | 0 | 1.2 |
| 0 | 25 | cone_pit | 500 | 13,996 | 10,559 | 3,437 | 175 | 429 | 0.478–0.520 | yes | 0 | 1.3 |
| 0 | 5 | cone_pit | 0 | 611 | 261 | 350 | 1 | 137 | 0.712–0.867 | yes | 0 | 0.3 |
| 0 | 50 | cone_pit | 0 | 55,145 | 20,772 | 34,373 | 96 | 1,389 | 0.784–0.804 | yes | 0 | 3.4 |

Notes:
- The coupling band at sea level 0 brackets the analytic coast at ρ = 0.7935 from Step 2's QA.
  Its width shrinks with resolution, from 0.04 at R = 25 km to 0.02 at R = 50 km.
- At sea levels −100, 0 and 200 m, `cone` and `cone_pit` produce identical Dirichlet counts and
  coupling edges. The pit changes nothing outside itself.
- At 500 m, `cone_pit` has 4 more Dirichlet vertices than `cone`. The Gaussian tail lowers the
  coast near the pit slightly, which is real terrain and not a partition defect. The BFS
  cross-check agrees.

## Seed sweep

| mesh seed | N | Dirichlet | active | endorheic | coupling edges | coupling ρ |
|---|---|---|---|---|---|---|
| 0 | 13,996 | 5,385 | 8,611 | 26 | 680 | 0.773–0.814 |
| 1 | 13,990 | 5,372 | 8,618 | 26 | 683 | 0.774–0.813 |
| 2 | 13,916 | 5,365 | 8,551 | 23 | 693 | 0.772–0.813 |

The counts scale with N, and there is no seed-dependent bias.

## Timing

`build_partition` takes about 1 ms at 25 km and 3.4 ms at 50 km (55k vertices). That confirms the
decision not to persist Tier C to disk.

## Independent code review

_Placeholder: filled in after the `/code-review` pass and triage._

## Verdict

_Pending code review._
