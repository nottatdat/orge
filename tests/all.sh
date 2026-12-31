#!/bin/sh
# Runs every check of the project, or only the named parts: tests/all.sh [blood] [models] [python] [sklearn] [compare] [integrations]
#   blood         the notices, `blood check` and `blood test`
#   models        tests/check.py --fast: checksums of orge's models. Without --fast it also compares with XGBoost and CatBoost
#   python        builds the package's library and runs python/tests
#   sklearn       scikit-learn's own tests against ours, with the built-in kernels and with SciPy's library, and what goes with them; see learn/DESIGN.md
#   compare       our estimators against scikit-learn on random data, and learn/PARITY.md, which needs the logs of `sklearn`
#   integrations  DuckDB and ClickHouse, see integrations/README.md
# $REF_PYTHON is the Python for `models` (default .venv-ref, see README.md), $SK_PYTHON the one for `python`, `sklearn` and `compare` (default .venv-sk): scikit-learn 1.10.0, pandas and pytest.
set -eu
cd "$(dirname "$0")/.."
export PATH="$HOME/.blood/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
mkdir -p .build
export SK_PYTHON="${SK_PYTHON:-$PWD/.venv-sk/bin/python}"
S=learn/sktests

for part in ${*:-blood models python sklearn compare integrations}; do
    echo "== $part"
    case $part in
    blood)
        cmp NOTICE python/NOTICE; cmp LICENSE python/LICENSE
        blood check; blood test > .build/blood-test.log || { grep -v " cases=" .build/blood-test.log; exit 1; }
        tail -1 .build/blood-test.log ;;
    models) "${REF_PYTHON:-.venv-ref/bin/python}" tests/check.py --fast ;;
    python) python/native/build.sh; PYTHONPATH=$PWD/python/src "$SK_PYTHON" -m pytest -q -p no:cacheprovider python/tests ;;
    sklearn)
        for backend in builtin scipy; do
            $S/all.sh $backend
            ORGE_BACKEND=$backend "$SK_PYTHON" -m pytest -q -p no:cacheprovider $S/test_refuse.py $S/test_looser.py $S/test_honest.py
        done ;;
    compare)
        for name in params b boost cd forests trees; do
            ORGE_BACKEND=builtin "$SK_PYTHON" $S/compare_$name.py > .build/compare_$name.log || { tail -5 .build/compare_$name.log; exit 1; }
            if grep BAD .build/compare_$name.log; then exit 1; fi
        done
        "$SK_PYTHON" learn/tools/parity.py ;;
    integrations) make -C integrations test ;;
    *) echo "unknown part $part" >&2; exit 2 ;;
    esac
done
echo "all good"
