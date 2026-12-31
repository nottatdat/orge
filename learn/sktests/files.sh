#!/bin/sh
# scikit-learn's test files of our scope, one per line.
cd "$(dirname "$0")/.."
. sktests/env.sh
cd "$SK"
ls linear_model/tests/test_*.py linear_model/_glm/tests/test_glm.py tree/tests/test_*.py ensemble/_hist_gradient_boosting/tests/test_*.py
echo tests/test_common.py
for f in bagging base common forest gradient_boosting weight_boosting; do echo "ensemble/tests/test_$f.py"; done
