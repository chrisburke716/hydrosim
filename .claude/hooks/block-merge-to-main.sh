#!/bin/bash
# PreToolUse hook (Bash matcher): force a real permission prompt for any `git merge`
# that would land on `main`, converting CLAUDE.md's "never merge into main without
# explicit permission" from a prompt-level instruction into a technical guarantee.
#
# Uses permissionDecision "ask" rather than "deny" -- this forces an actual
# confirmation dialog shown to the user, not something the agent can self-approve by
# adding a sentinel/comment. That's the point: it doesn't depend on agent honesty.
#
# Detection is a pragmatic heuristic, not a full shell parser:
#   - Only commands that actually invoke `git merge` are considered at all.
#   - Flagged as "targets main" if either: the current branch (before this Bash
#     call runs) is main, or the command string also contains `git checkout main`
#     / `git switch main` (covers the common `git checkout main && git merge X`
#     pattern run as one call).
#   - This can over-trigger on an unusual `git merge X && git checkout main`
#     ordering (merge on a feature branch, then separately switch to main after,
#     with no merge happening on main at all) -- the string check doesn't track
#     command sequencing. Accepted tradeoff: worst case is one extra confirmation
#     prompt, not a missed unsafe merge.

input=$(cat)
cmd=$(echo "$input" | jq -r '.tool_input.command // empty')

if ! echo "$cmd" | grep -qE '\bgit[[:space:]]+merge\b'; then
  echo '{}'
  exit 0
fi

current_branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)

switches_to_main=false
if echo "$cmd" | grep -qE '\bgit[[:space:]]+(checkout|switch)[[:space:]]+main\b'; then
  switches_to_main=true
fi

if [ "$current_branch" = "main" ] || [ "$switches_to_main" = true ]; then
  cat <<'EOF'
{
  "hookSpecificOutput": {
    "hookEventName": "PreToolUse",
    "permissionDecision": "ask",
    "permissionDecisionReason": "This merges into main. CLAUDE.md: never merge into main without the user's explicit permission, even if every check passed. Confirm with the user before approving."
  }
}
EOF
  exit 0
fi

echo '{}'
exit 0
