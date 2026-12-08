# hydrosim

Personal, local-only procedural terrain + river/lake simulation. Architecture and numerics are
already settled — see `docs/HYDROSIM_PLAN.md` (read first) and `docs/HYDROSIM_DECISIONS.md`;
`docs/SIMULATION_SCHEME.md` is an explanatory write-up of the physics and numerics.
Ask before deviating from a decision in either doc; if an implementation finding contradicts
one, surface it rather than silently adapting. Check `.claude/notes/` for the current
implementation plan/status before starting new work.

## Commands

```
uv sync                                    # install/update dependencies
uv run pytest                              # run the test suite
uv run python scripts/mesh_quality_report.py   # Tier A mesh diagnostics (see --help for args)
uv run python scripts/mesh_render.py           # Tier A mesh visual QA render (see --help for args)
uv run python scripts/terrain_render.py        # Tier B terrain QA render + z-vs-rho profile (see --help)
uv run python scripts/terrain_stats.py         # Tier B stats per seed / --sweep FIELD v1 v2..: closed basins, volume, fill time, coast, anisotropy
uv run python scripts/partition_render.py      # Tier C partition QA render: ocean/land/endorheic + coupling edges (see --help)
uv run python scripts/hydro_run.py             # Tier D QA run: Manning K, dry-start rain, stats + depth snapshots/timeseries; records to runs/ (--no-record); --until-steady; --prefill starts closed basins full (see --help)
uv run python scripts/view_run.py              # live/scrub viewer: same flags as hydro_run (+ --until-steady); --replay, --screenshot PNG; ←/→ step (Shift ×10), Home/End; accumulation/catchments checkboxes (--overlay, --catchments)
uv run python scripts/benchmark_step.py        # per-substep cost vs N, numpy reference vs numba kernels
uv run python scripts/kmax_sweep.py            # K_max convergence/cost, per-lake level/tilt; cone_lake default, --generator ridged --prefill for real terrain (--plot PNG)
uv run python scripts/steady_compare.py runs/<key> ...   # steady-state criteria vs Q_out / depth-field "truth" times per run
uv run python scripts/accumulation_compare.py runs/<key>  # accumulation vs sim through-flow + catchment map/balance PNGs (--frame, --timeseries)
uv run python scripts/doc_figures.py           # regenerate the new figures in docs/SIMULATION_SCHEME.md (docs/images/scheme-*.png)
```

All commands assume the repo root as the working directory — see the cache gotcha below.

## Build-step lifecycle

1. **Plan** — Plan Mode, module-level plan written to `.claude/notes/`, sign-off before coding
   starts.
2. **Branch** — new branch off `main`.
3. **Implement** — tracked tasks, docstrings/comments as you go, commit freely.
4. **Test** — acceptance tests alongside the code (tier 1), plus tier 2/3 as the Testing
   philosophy below calls for.
5. **Close out** — run the `close-out-build-step` skill (or the equivalent manual sequence):
   manual QA, QA write-up, independent code review, fix triage, revised QA write-up, CLAUDE.md
   currency audit.
6. **Merge** — only with explicit permission.

Phases 1-2 and 6 are detailed in Working practices below; phase 5 is detailed in its own skill
(`.claude/skills/close-out-build-step/`) rather than here, since it's a multi-step procedure, not
a standing principle.

## Working practices

**Plan before coding.** Each build step (`HYDROSIM_PLAN.md` §6) gets its own module-level plan,
written up and signed off before any code for that step is written.

**Plan docs live in the repo.** Save implementation plans to `.claude/notes/` (not just the
Claude Code plan-file cache) so planning context survives across sessions.

**Branching: one local branch per build step, no PRs.** There's no reviewer for a PR to serve.
Branch off `main` for each build step, push `main` to `origin` (github.com/chrisburke716/hydrosim,
private) after each merge so the project is tracked on GitHub — but feature branches stay
local-only, not pushed, since there's still no PR workflow.

**Never change `main` without explicit permission.** Commit freely while working on a build
step's branch. Once that step's acceptance checks pass, stop and let the user review before any
`git merge` into `main` — do not merge on your own judgment, even if the checks pass. The same
goes for any other change to `main` (direct commits, resets, etc.) — do tooling/doc work on a
branch too. Hard-enforced in two layers — don't try to route around either:
- A git `reference-transaction` hook (`.claude/hooks/git-reference-transaction.sh`) refuses any
  update to `refs/heads/main` from a Claude Code session (`CLAUDECODE=1`) unless the command
  carries `HYDROSIM_ALLOW_MAIN_UPDATE=1`. The user's own terminal is unaffected.
- A `PreToolUse` hook (`.claude/hooks/guard-main-approval.sh`) forces a real approval prompt for
  any Bash command containing that variable (or `CLAUDECODE`).

So once the user has OK'd a merge: `HYDROSIM_ALLOW_MAIN_UPDATE=1 git merge --ff-only <branch>`
from `main`, and they confirm in the dialog. `.git/hooks` isn't versioned, so a fresh clone
needs `ln -s ../../.claude/hooks/git-reference-transaction.sh .git/hooks/reference-transaction`;
`bash .claude/hooks/test-guard-main.sh` self-tests the git hook in a throwaway repo.

**Docstrings + targeted comments, not silence.** Every public function/class gets a docstring
covering its functionality and contract (units, invariants, what's guaranteed vs. not). Add an
inline comment wherever a future maintainer needs context to change the code safely — a non-
obvious formula, why one approach was chosen over another, an assumption that would silently
break. Skip comments that just restate the code.

**Tier caches are CWD-relative.** `build_mesh` writes to `./cache/` and `build_terrain` to
`./cache/terrain/`, relative to the working directory, not the repo root — run commands from
repo root (per `## Commands` above) or the cache will land somewhere unexpected. Tests that
must not touch the repo cache need to chdir *before* building, including in module-scoped
fixtures (which run before function-scoped ones). Shared test meshes live in
`tests/conftest.py` as session-scoped fixtures that already do this — reuse them rather
than building new meshes per test file.

**Cache keys see config, not code.** A tier's key hashes its config fields plus explicit
constants (`_POISSON_K` in `mesh/state.py`, `_TERRAIN_CODE_VERSION` in `terrain/state.py`,
`_PARTITION_CODE_VERSION` in `hydro/partition.py` — Tier C isn't persisted, but runs key on it).
When changing code that alters a tier's output for an unchanged config, bump/include the
relevant constant, or stale cached arrays get served silently. Recorded runs (`./runs/<run_key>/`,
CWD-relative like the caches) key on `_STEPPER_CODE_VERSION` in `hydro/stepper.py` and are
*resumed and extended* when the key matches — bump it for any change to the Tier D trajectory
(stepper, conductance, rain, frame diagnostics), or new code silently appends to an old run.
The prefill (`stepper.initial_h`) uses `depressions.priority_flood`, so a change to the
flood's fill output (e.g. via `flood_tree`) is a trajectory change and needs the bump too.
The converse also bites: adding a field to a config dataclass changes every key of that tier
(step 8's TerrainConfig/HydroConfig fields orphaned every recorded run), so expect to re-run QA
runs after one. One writer per run (flock in `record.open_run`): don't point a live `view_run.py` at a run
`hydro_run.py` is writing — use `view_run.py --replay`, which re-reads the files every 2 s.

**The numba kernels mirror a numpy reference, bit for bit.** `hydro/kernel.py` re-implements
`conductance.edge_conductance` + `stepper.stable_dt`/`advective_dt`/`step` and
`Simulation` runs it by default (`backend="numpy"` selects the reference). It is bit-identical
because every per-row sum runs in CSR entry order, as numpy's `bincount` does, and the pairwise
numpy sums (Q_in, Q_out) stay in numpy. Change the two together: `tests/test_kernel.py` asserts
exact equality, so a one-sided change fails there. No `fastmath`/`parallel` in our kernels, both
of which would break that (numba's own `np.cbrt` relies on a local fastmath rewrite to libm
`cbrt`; `test_numba_cbrt_matches_numpy` guards it). A trajectory change still needs the
`_STEPPER_CODE_VERSION` bump.

**Pick the analytic terrain for the behaviour you need.** `cone` has no closed basins and
reaches a true steady state. `cone_pit`'s sub-sea-level pit exists for the Tier C tests: it
takes ~a simulated year to fill at 10 mm/hr, so it never spills in practice. `cone_lake` is
a shallow basin that spills at ~17 h and then carries throughflow, so use it for anything
lake- or K_max-related. `ridged` is the real terrain: 60-90 closed basins that take weeks
to fill from rain, so pass `--prefill` for anything needing a steady state (a dry start
doesn't reach one in practical time).

**QA scripts may import PyVista directly.** `scripts/*_render.py` are diagnostic, outside the
simulation/viz path — an accepted exception to `HYDROSIM_PLAN.md` §4's PyVista seam (see
`triangulate.py`'s `to_pyvista` docstring). Simulation code still must not.

**Manual QA before requesting merge review.** Automated tests aren't sufficient on their own for
a geometry-heavy build step — aggregate stats/histograms can look healthy while hiding a
spatially localized defect. Before asking for review: visually render the result (not just
check diagnostic histograms), sweep the parameter range the relevant doc specifies rather than
just one default scale, and spot-check a couple of other seeds for systematic bias. Keep this
lightweight and ad hoc, not a fixed checklist to automate. See the `close-out-build-step` skill
for how this fits into the full sequence.

**Independent code review before merge.** Run the built-in `/code-review` skill (not the
PR-based plugin version — this project has no PR) as a fresh agent against the branch diff, not
reasoned about in this session's own context, to avoid confirmation bias on code just written.
Verify its load-bearing claims before acting on them — reproduce failure-mode claims, re-read
cited code, check cited files/lines are accurate — and correct any wrong citations before
presenting. Findings that are mechanical and don't change behavior for any valid input (crash
guards, comment corrections, O(n)->O(1) swaps with identical semantics) get auto-applied without
asking. Anything that changes behavior for valid inputs, touches a documented architectural
rule, or is genuinely ambiguous in severity/scope stops for the user's decision (fix / accept as
a deliberate trade-off / other) before being applied or dismissed. After applying any fixes,
re-run the full test suite and re-run whichever manual QA steps the fix could plausibly affect
(e.g. re-time after a performance fix).

**QA results get written up in-repo, not as a PR.** One `.claude/notes/step-N-qa.md` per build
step: draft it right after manual QA (sweep/seed-sweep tables, timing — while fresh), then
revise it after the independent code review lands, adding a summary of what was fixed vs.
accepted as a deliberate trade-off and why, plus any numbers that changed from fixes (e.g.
re-timed performance). Include 2-3 representative screenshots under `.claude/notes/images/`, not
every render produced during QA — a handful of small PNGs is negligible repo weight. Deliberately
not GitHub PRs: the only real advantage a PR would add here is free image hosting, which doesn't
justify the push/GitHub-account dependency this project has otherwise avoided, for content only
the user will read.

## Testing philosophy

This is a personal project — it doesn't need bulletproof coverage — but the numerics mean a
wrong-but-plausible formula can silently produce a result that still "looks fine." Three tiers,
not a coverage target:

1. **Acceptance tests (required, one set per build step).** `HYDROSIM_PLAN.md` §6 specifies the
   physical/numerical invariant each build step must satisfy (mass conservation, well-
   balancedness, operator annihilates constants, etc.). These define "this build step is done" —
   write exactly these per step, no more, no fewer.

2. **Closed-form unit tests for non-trivial math.** Heuristic: *if a plausible-but-wrong
   implementation of this function would still pass the acceptance test, it needs its own test.*
   (Found via `edge_weights`: the Laplacian row-sum check is trivially zero regardless of
   whether the cotangent formula is right.) Use a small hand-built synthetic case (a handful of
   points, angles/areas computable on paper) with an expected answer checked independently of
   the formula under test — not a re-derivation of the same logic, which would just be circular.

3. **Cheap contract/invariant tests on shared plumbing.** Spacing invariants, determinism given
   a seed, cache round-tripping, CSR symmetry — not deep math, just "did a refactor silently
   break an assumption other code relies on." Fast, no exotic fixtures.

**What we don't do:** no coverage-percentage target; no testing glue/orchestration code whose
correctness is already implied by its tested components; no fuzzing/property-based testing
unless a specific bug class warrants it; no pass/fail tests for the diagnostic scripts (e.g.
`mesh_quality_report.py` — those are for human judgment); don't retrofit tests for old code "for
coverage's sake" — write the tier 2/3 tests alongside the function, same as tier 1.
