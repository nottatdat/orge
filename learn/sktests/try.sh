#!/bin/sh
# Rebuilds, runs one test file against our side and lists the failures: learn/sktests/try.sh linear_model/tests/test_ridge.py [pytest options]
cd "$(dirname "$0")/.."
. sktests/env.sh
[ -n "${NO_BUILD:-}" ] || ../python/native/build.sh || exit 1
f=$1; shift
sktests/run.sh ours "$f" "$@"
"$PY" sktests/failures.py "sktests/log/$("$PY" sktests/check.py --folder ours "$ORGE_BACKEND")/$(echo "$f" | tr / .).jsonl"
