# hydrosim

Personal, local-only procedural terrain + river/lake simulation. Architecture and numerics are
already settled — see `docs/HYDROSIM_PLAN.md` (read first) and `docs/HYDROSIM_DECISIONS.md`.
Ask before deviating from a decision in either doc; if an implementation finding contradicts
one, surface it rather than silently adapting. Check `.claude/notes/` for the current
implementation plan/status before starting new work.

## Commands

```
uv sync                                    # install/update dependencies
uv run pytest                              # run the test suite
uv run python scripts/mesh_quality_report.py   # Tier A mesh diagnostics (see --help for args)
uv run python scripts/mesh_render.py           # Tier A mesh visual QA render (see --help for args)
```

All commands assume the repo root as the working directory — see the cache gotcha below.

## Working practices

**Plan before coding.** Each build step (`HYDROSIM_PLAN.md` §6) gets its own module-level plan,
written up and signed off before any code for that step is written.

**Plan docs live in the repo.** Save implementation plans to `.claude/notes/` (not just the
Claude Code plan-file cache) so planning context survives across sessions.

**Branching: one local branch per build step, no PRs.** This is solo and local-only, so there's
no reviewer for a PR to serve. Branch off `main` for each build step, no pushing to a remote by
default.

**Never merge into `main` without explicit permission.** Commit freely while working on a build
step's branch. Once that step's acceptance checks pass, stop and let the user review before any
`git merge` into `main` — do not merge on your own judgment, even if the checks pass.

**Docstrings + targeted comments, not silence.** Every public function/class gets a docstring
covering its functionality and contract (units, invariants, what's guaranteed vs. not). Add an
inline comment wherever a future maintainer needs context to change the code safely — a non-
obvious formula, why one approach was chosen over another, an assumption that would silently
break. Skip comments that just restate the code.

**Mesh cache is CWD-relative.** `hydrosim/mesh/state.py`'s `build_mesh` writes to `./cache/`
relative to the working directory, not the repo root — run commands from repo root (per
`## Commands` above) or the cache will land somewhere unexpected.

**Manual QA before requesting merge review.** Automated tests aren't sufficient on their own for
a geometry-heavy build step — aggregate stats/histograms can look healthy while hiding a
spatially localized defect. Before asking for review: visually render the result (not just
check diagnostic histograms), sweep the parameter range the relevant doc specifies rather than
just one default scale, and spot-check a couple of other seeds for systematic bias. Keep this
lightweight and ad hoc, not a fixed checklist to automate.

**QA results get written up in-repo, not as a PR.** One `.claude/notes/step-N-qa.md` per build
step, written when requesting merge review: sweep/seed-sweep tables (plain markdown, no images
needed), timing before/after any fixes, and a summary of any independent `/code-review` pass
(what was fixed vs. accepted as a deliberate trade-off, and why). Include 2-3 representative
screenshots under `.claude/notes/images/`, not every render produced during QA — a handful of
small PNGs is negligible repo weight. Deliberately not GitHub PRs: the only real advantage a PR
would add here is free image hosting, which doesn't justify the push/GitHub-account dependency
this project has otherwise avoided, for content only the user will read.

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
