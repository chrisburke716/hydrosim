---
name: close-out-build-step
description: Run the QA, independent code review, and documentation sequence for a finished build step, before requesting permission to merge into main. Use when a build step's implementation and its own acceptance/unit tests are complete and committed on its branch.
---

# Close out a build step

Run after a build step's implementation and acceptance/unit tests (Testing philosophy tiers 1-3
in `CLAUDE.md`) are complete and committed on its branch, before asking the user for permission
to merge.

## 1. Manual QA

- Run the full test suite (`uv run pytest`).
- Visually render the result, not just diagnostic histograms — catches spatially localized
  defects aggregate stats hide.
- Sweep the parameter range the relevant doc specifies, not just one default scale — check for
  graceful degradation at the extremes.
- Spot-check a couple of other seeds for systematic bias.
- Time the relevant cold-path operation at production scale if performance matters for this step.

Keep this lightweight and ad hoc, scaled to what this build step actually touches — not a fixed
checklist applied mechanically regardless of relevance.

## 2. Write the QA doc (first draft)

One `.claude/notes/step-N-qa.md`, written now while the numbers are fresh: render screenshots
(2-3 representative ones under `.claude/notes/images/`, not every render produced), sweep/
seed-sweep tables, timing. Leave a placeholder for the code-review summary — it gets filled in
after step 4.

## 3. Independent code review

- Launch the built-in `/code-review` skill as a fresh agent (background) against the branch
  diff — not reasoned about in this session's own context, to avoid confirmation bias on code
  just written. (Not the PR-based `code-review:code-review` plugin variant — this project has no
  PR.)
- When it reports back, verify the load-bearing claims yourself before acting: reproduce
  failure-mode claims, re-read cited code, check cited files/line numbers are accurate. Correct
  any wrong citations before presenting.

## 4. Triage and fix

Classify each surviving finding:
- **Mechanical, zero-behavior-change** (crash guards, comment corrections, O(n)->O(1) swaps with
  identical semantics): auto-apply, no need to ask first.
- **Behavior-changing, touches a documented architectural rule, or genuinely ambiguous** in
  severity/scope: present to the user and wait for a decision (fix / accept as a deliberate
  trade-off / other) before acting.

After applying any fixes: re-run the full test suite, and re-run whichever manual QA steps from
step 1 the fix could plausibly affect (e.g. re-time after a performance fix).

## 5. Revise the QA doc

Fill in the code-review summary from step 2's placeholder: what was fixed vs. accepted as a
deliberate trade-off, and why. Update any numbers that changed post-fix (e.g. timing).

## 6. Audit CLAUDE.md for currency

Run the `claude-md-management:claude-md-improver` skill. A build step typically adds scripts,
gotchas, or decisions worth capturing as working practices that weren't written down as they
happened — do this last, after any code-review fixes, so the audit sees the step's final state
rather than missing something a later fix introduced. Present the quality report and apply only
on confirmation, per that skill's own workflow.

## 7. Request merge

Summarize what's ready and ask for explicit permission to merge into `main`. Never merge without
it, even if every check passed — also hard-enforced by this repo's main-guard hooks (see "Never
change `main`" in CLAUDE.md for the approved merge command).
After merging, push `main` to `origin` so GitHub stays current (feature branches stay
local-only — see "Branching" in CLAUDE.md).

Include a call tree diagram of the new/changed code when this step introduced non-trivial new
call structure (multiple new functions/modules with call relationships worth seeing at a
glance) — skip it for a single-function fix or a docs-only change, where it wouldn't add
anything over the diff itself. This is a review aid for the moment of asking for merge
permission, not a persisted artifact — no need to save it to `.claude/notes/` unless asked.
