#!/bin/sh
# Runs all of scikit-learn's test files of our scope: learn/sktests/all.sh [builtin|scipy|LIBRARY|theirs], with JOBS files side by side (default 6).
# The word chooses our matrix library, see blood.py; `theirs` runs scikit-learn itself. Files with a log of the current code are not run again.
cd "$(dirname "$0")/.."
export ORGE_BACKEND="${1:-builtin}"
. sktests/env.sh
if [ "${2:-}" = one ]; then
    side=ours; [ "$ORGE_BACKEND" = theirs ] && side=theirs
    "$PY" sktests/check.py --current "$ORGE_BACKEND" "$3" || echo "$3: $(sktests/run.sh "$side" "$3" | tail -1)"
else
    sktests/files.sh | xargs -P "${JOBS:-6}" -n 1 sktests/all.sh "$ORGE_BACKEND" one
    [ "$ORGE_BACKEND" = theirs ] || "$PY" sktests/check.py "$ORGE_BACKEND"
fi
