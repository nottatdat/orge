#!/bin/sh
# Runs the tests of expected.txt again, going on after a failed check, and lists every failed check: learn/sktests/soft.sh [ours|theirs]. See soft.py.
set -eu
cd "$(dirname "$0")/.."
. sktests/env.sh
side=${1:-ours}
here=$PWD/sktests
log=$here/log/soft-$side.jsonl
mkdir -p "$here/log"
rm -f "$log"
files=$(sed -n '/^[a-z].*::/s/::.*//p' "$here/expected.txt" | sort -u)
cd "$SK"
SK_SIDE=$side SK_SOFT_LOG=$log SKLEARN_TESTS_GLOBAL_RANDOM_SEED=0 \
    "$PY" -m pytest -p plugin -p soft -p no:cacheprovider -q --no-header --tb=short --maxfail=100000 $files 2>&1 | tail -3
"$PY" "$here/soft_report.py" "$log"
