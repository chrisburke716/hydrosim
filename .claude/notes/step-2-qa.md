# Build Step 2 (analytic terrain, Tier B) — QA record

Manual QA done before asking for merge review of `step-2-analytic-terrain` into `main`. Automated
test results aren't repeated here; see `tests/test_terrain.py` for the tier 1/2/3 checks, and
`step-2-plan.md` for the design.

## Visual render

`scripts/terrain_render.py` colours the mesh by z. The colormap breaks at z = 0, the z = 0
contour is overlaid in black, and the ring vertices are marked in red. With `--profile` it also
writes a z-vs-ρ scatter.

**Production scale, defaults** (R = 25 km, r = 300 m, relief 1000 m, ring_depth 150 m, envelope
0.6 → 0.95):
- The coastline is a clean circle, and z decreases smoothly with no rings, spots or seams.
- The ring sits in a uniform flat ocean collar.

![production-scale top view](images/step-2-terrain-top-R25km.png)

**Profile at the same config:**
- The cone is linear out to ρ = 0.6.
- The smoothstep taper crosses z = 0 at ρ ≈ 0.79.
- z is flat at −150 m from ρ = 0.95 out to the ring.
- The scatter is a single thin curve, so z depends on ρ alone and there is no angular
  dependence.

![z vs rho profile](images/step-2-profile-R25km.png)

**Edge case: narrow envelope** (inner 0.9, outer 0.95, oblique view with 8× warp):
- The taper spans 1.25 km, which is only about 4 cells.
- The coastal "cliff" is visibly faceted at 8× exaggeration. That's mesh resolution of a
  steep feature, not a terrain defect.
- Worth remembering for Step 4: the slope here is about 0.2. Narrower envelopes or higher relief
  steepen it further, which tightens the advective dt bound.

![narrow envelope oblique](images/step-2-narrow-envelope-oblique.png)

The small-domain render (R = 5 km, r = 300 m, 611 points) was also checked. The coastline is
visibly polygonal at that resolution, but still round with no bias. Not saved.

## Parameter sweep

How the columns were computed:
- **Monotonicity violations:** the number of consecutive vertices, sorted by ρ, where z
  increases by more than 1e-9.
- **Coast ρ (mesh):** linearly interpolated z = 0 crossings along every sign-changing mesh edge,
  given as mean ± std.
- **Coast ρ (analytic):** the root of the envelope equation, found independently with `brentq`
  from a hand-written copy of the smoothstep (not the code under test).

| config | N | z min / max (m) | ring z | mono. violations | coast ρ (mesh) | coast ρ (analytic) | Tier B cold |
|---|---|---|---|---|---|---|---|
| R = 5 km | 611 | −150.0 / 960.8 | −150.0 | 0 | 0.7960 ± 0.0016 | 0.7935 | 0.6 ms |
| R = 25 km (default) | 13,996 | −150.0 / 992.6 | −150.0 | 0 | 0.7936 ± 0.0001 | 0.7935 | 1.0 ms |
| R = 50 km | 55,145 | −150.0 / 995.9 | −150.0 | 0 | 0.7936 ± 0.0000 | 0.7935 | 17.8 ms |
| relief = 100 m | 13,996 | −150.0 / 99.3 | −150.0 | 0 | 0.6918 ± 0.0001 | 0.6918 | 1.0 ms |
| ring_depth = 100 m | 13,996 | −100.0 / 992.6 | −100.0 | 0 | 0.8115 ± 0.0001 | 0.8114 | 1.1 ms |
| ring_depth = 200 m | 13,996 | −200.0 / 992.6 | −200.0 | 0 | 0.7805 ± 0.0000 | 0.7804 | 0.8 ms |
| envelope_inner = 0.3 | 13,996 | −150.0 / 992.6 | −150.0 | 0 | 0.6989 ± 0.0000 | 0.6989 | 0.6 ms |
| envelope_inner = 0.85 | 13,996 | −150.0 / 992.6 | −150.0 | 0 | 0.8943 ± 0.0000 | 0.8942 | 1.0 ms |
| envelope 0.9 → 0.95 | 13,996 | −150.0 / 992.6 | −150.0 | 0 | 0.9197 ± 0.0002 | 0.9199 | 1.0 ms |

The emergent coastline matches the analytic root to about 1e-4 in ρ at production scale. The
larger offset at R = 5 km (+0.0025, roughly 12 m) is linear-interpolation error across coarse
edges where z is curved. z max sits below `relief` because no vertex lies exactly at ρ = 0, and
the gap shrinks as N grows.

## Seed sweep

The cone is radially symmetric, so mesh seeds can only reveal sampling bias:

| mesh seed | N | z max (m) | coast ρ (mesh) | mono. violations |
|---|---|---|---|---|
| 0 | 13,996 | 992.6 | 0.7936 ± 0.0001 | 0 |
| 1 | 13,990 | 992.8 | 0.7936 ± 0.0001 | 0 |
| 2 | 13,916 | 992.5 | 0.7936 ± 0.0001 | 0 |

No seed-dependent bias. As expected, `terrain_seed` has no effect on the cone (z is
array-identical between seed 0 and seed 7).

## Timing

A cold Tier B build takes 1 ms at the 25 km default and 18 ms at 50 km (55k vertices), which is
negligible beside the 10–43 s cold mesh build. Caching the cone buys nothing in speed; it's
there to exercise the plumbing, as the plan intended.

## Independent code review

The built-in `/code-review` skill (effort high) was run in a fresh agent with no context from the
implementation session, against `main...step-2-analytic-terrain`. It returned 10 findings, none
of them in the terrain math. Before acting I reproduced the load-bearing claims:
- The cached test mesh `b61ab5c105bc5231.npz` was really being read from the repo's `cache/`.
- `tier_key(a=1000) != tier_key(a=1000.0)`.
- `split_cmap(-150, 0.2)` came out entirely blue.

**Fixed (mechanical; no change for valid inputs):**
- `TerrainConfig` now enforces its documented contract (`ring_depth > 0`,
  `0 < inner < outer <= 1`) in `__post_init__`, with a test. Before, `ring_depth=-10` built a
  dry ring and `envelope_outer=1.2` broke the flat collar, both silently.
- `split_cmap` clamps both colour bands, so an extremely lopsided z range can't produce an
  all-blue map. Its docstring no longer claims the break is "exactly" at 0; it's at the nearest
  colour step.
- `terrain_render.py` now generates its `TerrainConfig` flags from the dataclass fields. Fields
  added in Step 8 therefore can't silently stay at their defaults in renders. Flag names are
  unchanged, and the default render is pixel-identical to the QA screenshot.
- A shared `radial_fraction()` helper replaces the copies of the ρ computation in `cone` and the
  render script. The tests keep their own independent computation on purpose.
- Added the missing `main()` docstring.

**Fixed (your decision):**
- **Stale terrain cache after code changes.** The Tier B key couldn't see generator or envelope
  code. `_TERRAIN_CODE_VERSION` is now folded into `terrain_key`, with a comment saying to bump
  it, and a test checks that bumping it changes the key. This follows the `_POISSON_K`
  precedent from Step 1.
- **Test mesh read from the repo cache.** The module-scoped mesh fixture ran before the
  function-scoped chdir. It now builds in its own temp directory. I verified this by moving the
  repo's cached mesh aside: the terrain tests passed without recreating it. `test_mesh.py` is
  unchanged.

**Accepted as trade-offs:**
- **`tier_key` treats int and float values differently** (`1000` vs `1000.0`). The worst case is
  a redundant rebuild and a duplicate `.npz`, never a wrong result. Every in-repo caller already
  passes floats. Fixing it in the shared `tier_key` would invalidate all existing Tier A caches
  for no practical gain.
- **`tier_key(mesh_key=..., **asdict(config))` would collide if a `TerrainConfig` field were ever
  named `mesh_key`.** No field has that name; this is latent only.

**Dismissed:**
- **Z-fighting of the coastline line in top view.** The reviewer flagged it without checking a
  render. The coastline drew cleanly in all three top-view renders from QA.

Numbers after the fixes: 27 tests pass, up from 22 at the first draft. The fixes added 4
config-validation cases and 1 code-version test. The QA tables above are unaffected. Fix 1 changes only cache
keys, not z, and none of the other fixes touch generator output.

## Verdict

No outstanding issues. Ready to merge pending your review.
