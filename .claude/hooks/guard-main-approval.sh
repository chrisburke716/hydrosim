#!/bin/bash
# Claude Code PreToolUse hook (Bash matcher): force a real permission prompt for any
# command that uses the main-update approval variable, or tries to drop CLAUDECODE
# (which would switch off the git-side guard).
#
# The actual detection of "this moves main" lives in git-reference-transaction.sh, at
# the ref level, so no command-string parsing of merge/reset/push/... is needed here:
# git refuses the update unless HYDROSIM_ALLOW_MAIN_UPDATE=1 is set, and setting it
# trips this hook. Uses "ask" rather than "deny" so the user sees an actual dialog the
# agent can't self-approve.

input=$(cat)
cmd=$(echo "$input" | jq -r '.tool_input.command // empty')

if echo "$cmd" | grep -qE 'HYDROSIM_ALLOW_MAIN_UPDATE|CLAUDECODE'; then
  cat <<'JSON'
{
  "hookSpecificOutput": {
    "hookEventName": "PreToolUse",
    "permissionDecision": "ask",
    "permissionDecisionReason": "This command can update main (or disables the main guard). CLAUDE.md: never change main without the user's explicit permission. Approve only if the user has OK'd this change to main."
  }
}
JSON
  exit 0
fi

echo '{}'
exit 0
