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

The built-in `/code-review` skill (effort high) was run in a fresh background agent with no
context from the implementation session, against `main...step-3-partition`. It found **no
correctness bugs**. It confirmed that each plausible-but-wrong variant fails at least one test:
- no flood fill
- `<=` in place of `<`
- an unrestricted fill
- keying on the config instead of the key

It raised 9 smaller findings. Before acting I reproduced the load-bearing claims:
- The pit sits (0.7935 − 0.3) / 0.06 = 8.2σ from the coast.
- The test-scale basin has 1–3 endorheic vertices on mesh seeds 0–2, at both sea level 0 and
  sea level 200.
- Equal-N terrain from another mesh passes silently. This follows directly from the code. The
  reviewer itself corrected the skill's claim that a longer terrain array would also pass
  silently: unequal N raises.

**Fixed (mechanical; no change for valid inputs):**
- `build_partition` raises `ValueError` if `terrain.key` doesn't match `terrain_key(mesh,
  terrain.config)`, meaning the terrain was built on another mesh. A test covers it.
- Corrected the `cone_pit` comment, which said "5σ from both centre and coast". The pit is 5σ
  from the centre and about 8σ from the coast. The comment also now notes that the pit stays
  closed up to a sea level of about 0.51 · relief. The same correction was made in
  `step-3-plan.md`.
- Removed a redundant `& wet` from `ocean_mask`. Dry vertices already carry label −1, which is
  filtered out of the seed labels.

**Fixed (your decision):**
- **No code-version constant in the Tier C key.** Added `_PARTITION_CODE_VERSION`, folded into
  `partition_key`, with a test that bumping it changes the key. Nothing in Tier C is persisted
  yet, but Step 4 and recording will key runs on it (CLAUDE.md, "Cache keys see config, not
  code").
- **Fragile endorheic acceptance test.** The test now uses its own module-scoped mesh at
  r = 15 m (about 9k points), which resolves the pit as 15–18 vertices on seeds 0–2. Pit
  position and radius now come from `_PIT_RHO` and `_PIT_SIGMA`, the vertex count must be at
  least 10, and the containment bound is tightened from 3σ to 1.5σ. The cost is a 6.8 s cold
  fixture build, which takes the suite from about 4 s to about 10 s. `cone_pit` itself is
  unchanged, so the QA tables above still stand.

**Accepted as trade-offs:**
- **The key depends on int vs float `sea_level`.** This is the same `tier_key` behaviour
  already accepted in Step 2. The worst case is a redundant key, never a wrong result.
- **`partition_render.py` recomputes coupling edges instead of reusing `active_edge_mask`.** The
  coupling edges are a subset that the mask alone doesn't identify. Keeping the script's
  computation independent is mildly useful for a visual cross-check.
- **The generated-flag loop would mis-parse a future bool field.** It is latent: no bool fields
  exist, and the pattern is shared with `terrain_render.py`.

**Dismissed:**
- **Shoreline contour z-fighting in the render.** The reviewer didn't render it. The black
  contour draws cleanly in all three QA screenshots above.

Numbers after the fixes:
- 40 tests pass, up from 38 at the first draft. The fixes added the foreign-terrain test and the
  code-version test.
- The QA sweep was re-run after the mechanical fixes. All 12 rows are still identical to the
  BFS, with 0 Dirichlet vertices at or above sea level. The version-constant change affects
  keys only.

## Verdict

No outstanding issues. Ready to merge pending your review.
