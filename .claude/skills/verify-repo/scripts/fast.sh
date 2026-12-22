#!/usr/bin/env bash
# Stop hook. Exit 2 sends Claude back to work with stderr as the reason.
cd "${CLAUDE_PROJECT_DIR:-$(git rev-parse --show-toplevel)}" || exit 0
S=.claude/skills/verify-repo/scripts
[ -e .claude/.cache/stop-off ] && exit 0
[ -n "$(git status --porcelain --untracked-files=normal -- . ':!docs/' ':!.claude/.cache/')" ] || exit 0
source "$S/config.sh"
mkdir -p .claude/.cache
fail=0
if [ -n "$LINT_CMD" ]; then eval "$LINT_CMD" 1>&2 || fail=1; fi
cov=""; for p in $SOURCE_PATHS; do cov="$cov --cov=$p"; done
eval "$FAST_TEST_CMD $cov --cov-report=json:.claude/.cache/cov-fast.json" >.claude/.cache/fast-tests.log 2>&1
rc=$?
if [ $rc -ne 0 ] && [ $rc -ne 5 ]; then tail -n 30 .claude/.cache/fast-tests.log 1>&2; fail=1; fi
changed=$( { git diff --name-only HEAD; git ls-files --others --exclude-standard; } | grep '\.py$' | grep -v '^tests/' | sort -u)
if [ -n "$changed" ] && [ -f .claude/.cache/cov-fast.json ]; then
  python3 "$S/crap.py" --cov .claude/.cache/cov-fast.json --crap-max "$CRAP_MAX" --cc-max "$CC_MAX" --files $changed 1>&2 || fail=1
fi
[ $fail -eq 0 ] && exit 0
echo "Fast checks failed (see above). Fix them, or tell the user why they cannot pass yet." >&2
exit 2
