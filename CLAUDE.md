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
