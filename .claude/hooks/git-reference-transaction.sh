#!/bin/bash
# git `reference-transaction` hook: refuse any update to refs/heads/main made from a
# Claude Code session unless the command explicitly carries HYDROSIM_ALLOW_MAIN_UPDATE=1.
#
# Works at the ref level, so it covers every way main can move -- merge (incl.
# fast-forward), commit while on main, reset, rebase, pull, `branch -f`, `update-ref`,
# `push . x:main`, deletion -- without having to recognize the command. Pairs with
# guard-main-approval.sh (Claude Code PreToolUse), which forces a real user approval
# prompt for any Bash command containing HYDROSIM_ALLOW_MAIN_UPDATE. Net effect: Claude
# can only move main via a command the user has approved in a dialog.
#
# Scope: only enforced when CLAUDECODE=1 (set in Claude Code's Bash tool), so the
# user's own terminal git use is unaffected. Guards against accidental bypass, not a
# deliberately adversarial agent (which could edit this file or .git/hooks).
#
# Installed as a symlink, since .git/hooks isn't versioned (see CLAUDE.md):
#   ln -s ../../.claude/hooks/git-reference-transaction.sh .git/hooks/reference-transaction

# Only the "prepared" state can abort the transaction; ignore committed/aborted.
[ "$1" = "prepared" ] || exit 0
[ "$CLAUDECODE" = "1" ] || exit 0
[ "$HYDROSIM_ALLOW_MAIN_UPDATE" = "1" ] && exit 0

# stdin: one "<old-oid> <new-oid> <refname>" line per ref in the transaction.
while read -r old new ref; do
  if [ "$ref" = "refs/heads/main" ] && [ "$old" != "$new" ]; then
    cat >&2 <<'MSG'
Blocked: this would update refs/heads/main. CLAUDE.md requires the user's explicit
permission for any change to main. If the user has approved, re-run the command
prefixed with HYDROSIM_ALLOW_MAIN_UPDATE=1 -- that forces an approval prompt.
MSG
    exit 1
  fi
done
exit 0
