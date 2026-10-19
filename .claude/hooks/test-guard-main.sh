#!/bin/bash
# Self-test for git-reference-transaction.sh in a throwaway repo: every route that
# moves main must be blocked under CLAUDECODE=1, and allowed with the approval
# variable or outside Claude Code. Run: bash .claude/hooks/test-guard-main.sh
set -u
hook="$(cd "$(dirname "$0")" && pwd)/git-reference-transaction.sh"
repo=$(mktemp -d); trap 'rm -rf "$repo"' EXIT
cd "$repo" || exit 1
g() { git -c user.name=t -c user.email=t@t -c commit.gpgsign=false "$@"; }
g init -q -b main && g commit -q --allow-empty -m base
ln -s "$hook" .git/hooks/reference-transaction
g checkout -q -b feature && g commit -q --allow-empty -m feat && g checkout -q main

fails=0
expect() {  # expect <blocked|allowed> <label> <command...>
  local want=$1 label=$2; shift 2
  local before; before=$(git rev-parse main 2>/dev/null)
  "$@" >/dev/null 2>&1
  local after; after=$(git rev-parse main 2>/dev/null)
  local got=allowed; [ "$before" = "$after" ] && got=blocked
  [ "$got" = "$want" ] && r=ok || { r=FAIL; fails=$((fails + 1)); }
  printf '%-4s %-8s %s\n' "$r" "$want" "$label"
  # reset main to base for the next case, bypassing the guard
  CLAUDECODE= g update-ref refs/heads/main "$(git rev-parse feature~1)"
  CLAUDECODE= g checkout -q -f main
}

export CLAUDECODE=1
expect blocked "merge --ff-only"            g merge -q --ff-only feature
expect blocked "merge --no-ff"              g merge -q --no-ff -m m feature
expect blocked "commit on main"             g commit -q --allow-empty -m x
expect blocked "reset --hard"               g reset -q --hard feature
expect blocked "branch -f (from feature)"   sh -c 'git checkout -q feature && git branch -f main feature'
expect blocked "update-ref"                 g update-ref refs/heads/main feature
expect blocked "push . feature:main"        sh -c 'git checkout -q feature && git push -q . feature:main'
expect blocked "-C dir merge"               g -C "$repo" merge -q --ff-only feature
expect allowed "approved merge"             env HYDROSIM_ALLOW_MAIN_UPDATE=1 git merge -q --ff-only feature
expect allowed "outside Claude Code"        env -u CLAUDECODE git merge -q --ff-only feature
# Non-main refs must stay unaffected.
g checkout -q feature
before=$(git rev-parse feature); g commit -q --allow-empty -m more
[ "$(git rev-parse feature)" != "$before" ] && echo "ok   allowed  commit on feature branch" || { echo "FAIL allowed  commit on feature branch"; fails=$((fails + 1)); }

echo "failures: $fails"; exit $fails
