#!/bin/sh
# Runs one of scikit-learn's test files, unmodified, against one side: learn/sktests/run.sh ours|theirs linear_model/tests/test_ridge.py [pytest options]
# ORGE_BACKEND chooses our matrix library. Results go to log/ours-BACKEND/FILE.jsonl or log/theirs/FILE.jsonl in this folder.
set -u
cd "$(dirname "$0")/.."
side=$1; file=$2; shift 2
[ "$side" = theirs ] && ORGE_BACKEND=scipy
. sktests/env.sh
log=$PWD/sktests/log/$("$PY" sktests/check.py --folder "$side" "$ORGE_BACKEND")/$(echo "$file" | tr / .).jsonl
mkdir -p "$(dirname "$log")"
rm -f "$log" "$log.part"
start=$(date +%s.%N)
# scikit-learn's generic checks run for every estimator; take ours.
case $file in tests/test_common.py) export SK_ONLY_CHECKS=1;; esac
cd "$SK"
out=$(SK_SIDE=$side SK_LOG=$log.part OPENBLAS_NUM_THREADS=3 SKLEARN_TESTS_GLOBAL_RANDOM_SEED=0 \
    "$PY" -m pytest -p plugin -p no:cacheprovider -q --no-header --tb=no -x --maxfail=100000 "$file" "$@" 2>&1); code=$?
echo "$out" | tail -3
# 0: all passed, 1: some failed. Anything else is not a complete run and leaves no log.
[ $code -le 1 ] || exit $code
# The time of a log is that of its start, so that a library built during the run makes it old.
touch -d "@$start" "$log.part" && mv "$log.part" "$log"
