# Sourced by the scripts of this folder, in learn/: the Python that has scikit-learn 1.10.0 with its tests ($SK_PYTHON, by default .venv-sk in the project), and where these are.
PY=${SK_PYTHON:-$PWD/../.venv-sk/bin/python}
SK=$("$PY" -P -c 'import os, sklearn; print(os.path.dirname(sklearn.__file__))') || exit 1
export ORGE_BACKEND="${ORGE_BACKEND:-builtin}" PYTHONPATH="$PWD/sktests:$PWD/../python/src" PYTHONDONTWRITEBYTECODE=1
