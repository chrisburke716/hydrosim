# Build Step 1 (Tier A mesh) — QA record

Manual QA performed before requesting merge review of `step-1-mesh` into `main`, per
`CLAUDE.md`'s "Manual QA before requesting merge review" practice. Automated test
results aren't repeated here — see `tests/test_{mesh,geometry,ring,poisson,cache}.py`
and `CLAUDE.md`'s Testing philosophy for what each tier covers.

## Visual render

`scripts/mesh_render.py` renders the triangulation directly (ring vertices in red),
catching spatially localized defects that aggregate histograms can't show.

**Debug scale** (R=1000m, r=50m, seed=0) — individual triangles are resolvable:
uniform coverage, no skinny-triangle clusters, crisp circular ring.

![debug scale render](images/step-1-render-debug-scale.png)

**Edge case, below the doc's stated domain range** (R=1500m, r=300m, seed=0) — still
clean even with only 69 points (31 ring + 38 interior); no degenerate slivers despite
the sparse point set.

![edge case render](images/step-1-render-edge-case-R1500.png)

At production scale (R=25000m, r=300m, ~14k points) a full-disc render just reads as
uniform texture — individual triangles aren't resolvable at that zoom, so it wasn't
worth saving here; useful mainly as a density/gap sanity check, which it passed.

## Parameter sweep

`scripts/mesh_quality_report.py` across the domain-size range, r=300m fixed:

| R (domain) | N points | valence mean | min angle | interior/domain area ratio |
|---|---|---|---|---|
| 1,500 m (below doc range — stress test) | 69 | 5.01 | 36.0° | 0.753 |
| 5,000 m (doc's 10 km lower bound) | 622 | 5.66 | 32.0° | 0.924 |
| 25,000 m (doc default, 50 km) | 13,945 | 5.92 | 30.3° | 0.984 |

The area-ratio trend (0.75 → 0.98) makes physical sense: the ring collar width is
roughly fixed, so it eats a shrinking fraction of domain area as R grows — no sign of
ungraceful degradation at the small end.

## Seed sweep

5 seeds at production scale (R=25000m, r=300m):

| seed | N points | valence mean | min angle | area ratio | Lloyd iters |
|---|---|---|---|---|---|
| 0 | 13,945 | 5.92 | 30.27° | 0.984 | 12 |
| 1 | 13,883 | 5.92 | 31.04° | 0.984 | 12 |
| 2 | 13,947 | 5.92 | 31.19° | 0.984 | 12 |
| 3 | 13,987 | 5.92 | 31.27° | 0.984 | 13 |
| 4 | 13,970 | 5.92 | 31.09° | 0.984 | 12 |

Tight agreement across seeds — no systematic seed-dependent bias in aggregate quality.
Also eyeballed two seeds at debug scale (where triangles are actually visible);
both uniform, no directional artifacts.

## Timing

Cold build (Bridson + Lloyd + Delaunay + geometry) at production scale (R=25000m,
r=300m, default `MeshConfig` Lloyd settings), no cache:

| | time | points | triangles |
|---|---|---|---|
| Before code-review fixes | 12.0s | 13,945 | 27,365 |
| After code-review fixes | 10.4s | 13,996 | 27,467 |

~13% faster, from removing the duplicate Delaunay rebuild on cache miss and making
Bridson's active-list removal O(1). Cached reload is near-instant either way (~5ms).
Point count differs slightly between the two rows for the *same* seed/config — the
active-list swap-with-last change altered which point the RNG's index draws resolve
to after a removal, so a seed no longer reproduces the exact pre-refactor point cloud
(still a valid, deterministic Poisson-disk sample either way).

## Independent code review

Ran the built-in `/code-review` skill fresh (no context from the implementation
session) against the full `step-1-mesh` diff. 10 findings; I independently verified
the load-bearing claims (reproduced the `ring_points` ZeroDivisionError, confirmed
`np.clip(nan, ...)` passes NaN through, confirmed the duplicate-Delaunay call by
re-reading `state.py`) before acting, and corrected two citation errors in the raw
report (a fabricated line number, and a "leftover cache file" framing that was
actually just the gitignored cache directory working as designed).

**Fixed** (commits on `step-1-mesh`):
- `ring_points` crashed with a raw `ZeroDivisionError` for small R/r ratios — now
  raises a clear `ValueError`.
- `edge_weights`' clip comment overclaimed protection against NaN — corrected, no
  behavioral change (shouldn't occur given Poisson-disk's min-spacing guarantee).
- `mesh_render.py` imports `pyvista` directly, contradicting `triangulate.py`'s
  "only two places" rule — documented as an accepted QA-script exception in both
  files rather than restructured away.
- Tier A cache key omitted `_POISSON_K` — a change to that constant would have
  silently served stale cached arrays. Now included in `tier_key()`.
- `build_mesh` triangulated the same points twice on every cache miss — extracted
  `run_mesh_pipeline` as the one place the pipeline is implemented; only
  re-triangulates on an actual cache hit now.
- Bridson's `active.pop(active_pos)` was O(n) per removal — swapped to O(1)
  swap-with-last.
- The ring→Bridson→Lloyd→Delaunay pipeline was reimplemented three times
  (`state.py`, `mesh_quality_report.py`, `mesh_render.py`) with `k=30` and Lloyd
  defaults duplicated as magic literals — three consumers crossed
  `HYDROSIM_PLAN.md`'s own stated threshold for introducing shared wiring, so both
  scripts now call `run_mesh_pipeline` directly, with CLI defaults sourced from
  `MeshConfig`'s dataclass fields.

**Accepted as-is** (deliberate, already-reasoned trade-offs, not oversights):
- `_polygon_centroid` (Lloyd) has no closed-form unit test — correctly matches our
  own Testing-philosophy tier-2 heuristic, but this was explicitly discussed and
  deferred as "Tier 3" earlier in this project, not missed.
- `cell_areas` trusts scipy's Voronoi vertex ordering without re-sorting — a
  deliberate, empirically-verified-at-dev-time decision (200 random points, zero
  ordering mismatches), documented in the function's own docstring. The gap is real
  only in the narrow sense that a future scipy version change has no regression test
  to catch it.

## Verdict

No outstanding issues. Ready to merge pending your review.
